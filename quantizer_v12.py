import os
import re
import socket
import socketserver
import struct
import subprocess
import sys
import json
import threading
import time
import shutil
import atexit
import signal


#DEFAULT_TEMP_STORAGE = '~/Documents/local_share'
DEFAULT_TEMP_STORAGE = '/media/kecso/8t_nvme'
UPLOAD_PREFIX = 'DevQuasar'
UPLOAD_SUFFIX = '-GGUF'
# Deliberately shares v6's lock file so v6 through v11 still see each other's runs.
LOCK_FILE = '/tmp/quantizer_v6.lock'
# The script calls ./build/bin/* and convert_hf_to_gguf.py relative to a llama.cpp checkout.
# It lives in sandbox now, so it switches into this directory at startup.
LLAMA_CPP_DIR = os.environ.get('LLAMA_CPP_DIR', os.path.expanduser('~/Documents/workspace/llama.cpp'))
# Used by --dequantize for checkpoints convert_hf_to_gguf.py can't read directly (MXFP8 / NVFP4).
DEQUANTIZER = os.environ.get('DEQUANTIZER', os.path.expanduser(
    '~/Documents/workspace/minimax-m3_dequantizer_mxfp8-nvfp4-bf16/mxfp8_nvfp4_to_bf16.py'))
DEQUANT_METHODS = ('mxfp8',)
SPACE_MULTIPLIER = 4       # need 4x current quant size free to overlap quant+upload
MAX_FILE_SIZE = 49 * 1024 * 1024 * 1024  # 49 GB (HF XET compatible)

QUANT_MAP = {
    '2': 'Q2_K',
    '3': 'Q3_K_M',
    '4': 'Q4_K_M',
    '5': 'Q5_K_M',
    '6': 'Q6_K',
    '8': 'Q8_0',
}
DEFAULT_QUANT_TYPES = ['Q2_K', 'Q4_K_M', 'Q5_K_M', 'Q3_K_M', 'Q8_0', 'Q6_K']


def parse_targetquants(value):
    """Parse e.g. '2,3,5' or '[2,3,5]' into ['Q2_K','Q3_K_M','Q5_K_M']."""
    value = value.strip().strip('[]')
    result = []
    for token in value.split(','):
        token = token.strip()
        if token in QUANT_MAP:
            result.append(QUANT_MAP[token])
        elif token:
            result.append(token)  # allow raw type like Q4_K_M directly
    if not result:
        print(f"Error: --targetquants produced an empty list from '{value}'")
        sys.exit(1)
    return result


def fmt_bytes(n):
    return f"{n / (1024**3):.1f} GB"


def get_free_space(path):
    return shutil.disk_usage(os.path.expanduser(path)).free


# ---------------------------------------------------------------------------
# Bandwidth limiting
#
# Every byte this script moves goes through the `hf` CLI in a child process, so
# there is no Python socket here to throttle. Instead we run a small HTTP
# CONNECT proxy in-process and point the children at it through HTTPS_PROXY.
# All transfers are then relayed by us, and one token bucket per direction -
# shared by every connection - caps the aggregate rate. Needs no root and no
# external tool.
#
# Xet is turned off while a limit is active: hf_xet is a Rust extension that
# opens its own sockets, and its proxy support is not worth betting on. The
# plain httpx path in huggingface_hub always honours the proxy env vars.
# ---------------------------------------------------------------------------

UNLIMITED_RATE = 1024 ** 4     # stand-in for "no cap" on the untouched direction
RELAY_CHUNK = 128 * 1024

RATE_UNITS = {
    '': 1, 'b': 1, 'byte': 1, 'bytes': 1,
    'k': 1024, 'kb': 1024, 'kib': 1024,
    'm': 1024 ** 2, 'mb': 1024 ** 2, 'mib': 1024 ** 2,
    'g': 1024 ** 3, 'gb': 1024 ** 3, 'gib': 1024 ** 3,
    'kbit': 1000 / 8, 'kbps': 1000 / 8,
    'mbit': 1000 ** 2 / 8, 'mbps': 1000 ** 2 / 8,
    'gbit': 1000 ** 3 / 8, 'gbps': 1000 ** 3 / 8,
}


def parse_rate(value):
    """Parse '20M', '1.5MB/s', '500k' or '80mbit' into bytes per second.

    A bare number, or a k/M/G suffix, is bytes - that is what people mean when
    they look at a download progress bar. Bit rates need an explicit bit unit.
    """
    m = re.match(r'^\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z/]*)\s*$', value or '')
    if not m:
        print(f"Error: cannot parse rate '{value}' (try 20M, 500k or 80mbit)")
        sys.exit(1)
    unit = m.group(2).lower().replace('/s', '')
    if unit not in RATE_UNITS:
        print(f"Error: unknown rate unit '{m.group(2)}' in '{value}'")
        print(f"       known units: {', '.join(u for u in RATE_UNITS if u)}")
        sys.exit(1)
    rate = float(m.group(1)) * RATE_UNITS[unit]
    if rate < 1024:
        print(f"Error: rate '{value}' is below the 1 KB/s minimum")
        sys.exit(1)
    return rate


def fmt_rate(rate):
    if rate >= UNLIMITED_RATE:
        return "unlimited"
    if rate >= 1024 ** 2:
        return f"{rate / 1024 ** 2:.1f} MB/s"
    return f"{rate / 1024:.0f} KB/s"


class _TokenBucket:
    """Rate cap shared by every relayed connection in one direction."""

    def __init__(self, rate):
        self.rate = float(rate)
        self.capacity = max(self.rate * 0.25, 64 * 1024)   # 250 ms of burst
        self.tokens = self.capacity
        self.stamp = time.monotonic()
        self.cv = threading.Condition()

    def take(self, want):
        """Block until at least one byte is allowed, then grant up to `want`."""
        with self.cv:
            while True:
                now = time.monotonic()
                self.tokens = min(self.capacity, self.tokens + (now - self.stamp) * self.rate)
                self.stamp = now
                if self.tokens >= 1:
                    granted = int(min(want, self.tokens))
                    self.tokens -= granted
                    return granted
                # nothing notifies us - tokens come back with time, so sleep for
                # exactly as long as one byte takes to refill
                self.cv.wait(timeout=max((1 - self.tokens) / self.rate, 0.005))

    def refund(self, n):
        if n <= 0:
            return
        with self.cv:
            self.tokens = min(self.capacity, self.tokens + n)


def _close(sock):
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    try:
        sock.close()
    except OSError:
        pass


def _relay(src, dst, bucket, close_both_on_eof):
    """Copy src -> dst at the bucket's rate, then tear the right amount down.

    The teardown matters. On EOF from upstream the reply is over, so both ends
    must close - a response body with no Content-Length ends at close, and a
    client left waiting for an EOF that never comes just hangs. On EOF from the
    client we only half-close, so a reply still in flight can finish.
    """
    try:
        while True:
            allowed = bucket.take(RELAY_CHUNK)
            data = src.recv(allowed)
            if not data:
                break
            bucket.refund(allowed - len(data))
            dst.sendall(data)
    except OSError:
        close_both_on_eof = True   # a real error kills the whole tunnel

    if close_both_on_eof:
        _close(src)
        _close(dst)
    else:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


class _ThrottleProxyHandler(socketserver.BaseRequestHandler):
    def handle(self):
        client = self.request
        upstream = None
        try:
            head = b''
            while b'\r\n\r\n' not in head:
                chunk = client.recv(65536)
                if not chunk or len(head) > 64 * 1024:
                    return
                head += chunk

            parts = head.split(b'\r\n', 1)[0].decode('latin-1').split()
            if len(parts) < 2:
                return
            method, target = parts[0].upper(), parts[1]

            if method == 'CONNECT':
                host, _, port = target.rpartition(':')
                upstream = socket.create_connection((host, int(port)), timeout=30)
                client.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
                leftover = head.split(b'\r\n\r\n', 1)[1]
                if leftover:
                    upstream.sendall(leftover)
            else:
                # plain HTTP: absolute-URI request, forward it verbatim
                m = re.match(r'^https?://([^/:]+)(?::(\d+))?', target)
                if not m:
                    return
                upstream = socket.create_connection((m.group(1), int(m.group(2) or 80)), timeout=30)
                upstream.sendall(head)

            client.settimeout(None)
            upstream.settimeout(None)
            down = threading.Thread(
                target=_relay,
                args=(upstream, client, self.server.down_bucket, True),
                daemon=True
            )
            down.start()
            _relay(client, upstream, self.server.up_bucket, False)
            down.join()
        except OSError:
            pass
        finally:
            _close(upstream)
            _close(client)


class _ThrottleProxy(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


def start_bandwidth_limit(down_rate, up_rate, dryrun=False):
    """Route every child process's HTTP traffic through the throttling proxy."""
    if dryrun:
        print(f"## Would cap bandwidth: down {fmt_rate(down_rate)}, up {fmt_rate(up_rate)}")
        return None

    server = _ThrottleProxy(('127.0.0.1', 0), _ThrottleProxyHandler)
    server.down_bucket = _TokenBucket(down_rate)
    server.up_bucket = _TokenBucket(up_rate)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    url = f"http://127.0.0.1:{server.server_address[1]}"
    for var in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
        os.environ[var] = url
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    os.environ['NO_PROXY'] = os.environ['no_proxy'] = 'localhost,127.0.0.1'

    print(f"Bandwidth limit: down {fmt_rate(down_rate)}, up {fmt_rate(up_rate)} "
          f"(local proxy {url}, xet disabled)")
    return url


def release_lock():
    if os.path.exists(LOCK_FILE):
        os.remove(LOCK_FILE)


def acquire_lock():
    if os.path.exists(LOCK_FILE):
        try:
            with open(LOCK_FILE) as f:
                pid = int(f.read().strip())
            try:
                os.kill(pid, 0)
                running = True
            except (ProcessLookupError, PermissionError):
                running = False
            if running:
                ans = input(
                    f"WARNING: another instance of the quantizer is already running "
                    f"(PID {pid}). Continue anyway? [y/N] "
                )
                if ans.strip().lower() != 'y':
                    sys.exit(1)
        except (ValueError, IOError):
            pass  # stale/corrupt lock file, overwrite
    with open(LOCK_FILE, 'w') as f:
        f.write(str(os.getpid()))
    atexit.register(release_lock)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))


def is_mistral_format_checkpoint(model_path):
    """Native Mistral format (params.json + consolidated-*.safetensors, no HF shards).

    convert_hf_to_gguf.py only reads these checkpoints with --mistral-format, which
    routes through mistral_common instead of the HF architecture registry. The shape
    of the directory is the reliable marker; some HF repos carry a params.json for
    reference, so the absence of model.safetensors is part of the check.
    """
    if not os.path.exists(os.path.join(model_path, 'params.json')):
        return False
    if (os.path.exists(os.path.join(model_path, 'model.safetensors'))
            or os.path.exists(os.path.join(model_path, 'model.safetensors.index.json'))):
        return False
    return any(fname.startswith('consolidated-') and fname.endswith('.safetensors')
               for fname in os.listdir(model_path) if os.path.isfile(os.path.join(model_path, fname)))


def has_vision_tensors(model_path):
    names = get_safetensors_tensor_names(model_path)
    if not names:
        return True
    markers = ('vision', 'visual', 'mm_projector', 'multi_modal_projector', 'vpm')
    return any(any(m in name.lower() for m in markers) for name in names)


def is_vision_model(model_path):
    config_path = os.path.join(model_path, 'config.json')
    if not os.path.exists(config_path):
        return False
    try:
        with open(config_path, 'r') as f:
            config = json.load(f)
        # GLM loop has visual weights but the converter has no mmproj path for it yet
        if any(a.startswith('GlmLoop') for a in config.get('architectures') or []):
            return False
        if 'vision_config' in config:
            return has_vision_tensors(model_path)
        if 'mm_vision_tower' in config:
            return has_vision_tensors(model_path)
        if config.get('use_mm_proj', False):
            return has_vision_tensors(model_path)
        # DeepSeek-V4 (e.g. DeepSeek-V4-Flash-Vision-Exp) has no nested vision_config —
        # the vision hparams sit flat at the top level, and convert_hf_to_gguf.py gates
        # the mmproj export on vision_n_layers > 0 (DeepseekV4FlashVisionModel).
        if config.get('vision_n_layers', 0):
            return has_vision_tensors(model_path)
        return False
    except (json.JSONDecodeError, IOError):
        return False


def get_safetensors_tensor_names(model_path):
    """Collect tensor names from a HF checkpoint without needing the safetensors/torch libs.

    Checks the sharded index first, falling back to a single model.safetensors file by
    parsing its header directly (an 8-byte little-endian length prefix + a JSON blob).
    """
    index_path = os.path.join(model_path, 'model.safetensors.index.json')
    if os.path.exists(index_path):
        try:
            with open(index_path) as f:
                return set(json.load(f).get('weight_map', {}).keys())
        except (json.JSONDecodeError, IOError):
            return set()

    single_path = os.path.join(model_path, 'model.safetensors')
    if os.path.exists(single_path):
        try:
            with open(single_path, 'rb') as f:
                header_len = struct.unpack('<Q', f.read(8))[0]
                header = json.loads(f.read(header_len))
            return {k for k in header.keys() if k != '__metadata__'}
        except (OSError, json.JSONDecodeError, struct.error):
            return set()

    # Native Mistral format: many consolidated-N-of-M.safetensors shards, same header
    # layout as model.safetensors. Only the headers are read, so this stays cheap even
    # for a 54-shard release.
    consolidated = sorted(fname for fname in os.listdir(model_path)
                          if fname.startswith('consolidated-') and fname.endswith('.safetensors'))
    if consolidated:
        names: set[str] = set()
        for fname in consolidated:
            try:
                with open(os.path.join(model_path, fname), 'rb') as f:
                    header_len = struct.unpack('<Q', f.read(8))[0]
                    header = json.loads(f.read(header_len))
                names |= {k for k in header.keys() if k != '__metadata__'}
            except (OSError, json.JSONDecodeError, struct.error):
                continue
        if names:
            return names

    return set()


# Tensors that only ever appear in a DSpark-shaped draft head. DeepSeek-V4 ships its
# draft weights under the same 'mtp.' prefix as a classic NextN head, but the two have
# completely different tensor sets and need different converter flags:
#
#   NextN  -> e_proj / h_proj / enorm / hnorm   -> --mtp
#   DSpark -> main_proj / main_norm / markov_head / confidence_head -> --dspark
#
# convert_hf_to_gguf.py's --mtp path only knows how to rekey the NextN names; every other
# suffix falls through to a bare 'layers.{N}.{suffix}' that DeepseekV4Model's tensor map
# has no entry for, so --mtp on a DSpark head dies with
# "ValueError: Unsupported DeepSeek-V4 tensor 'layers.43.main_norm.weight'".
DSPARK_MARKER_SUFFIXES = (
    'main_proj.',
    'main_norm.',
    'markov_head.',
    'confidence_head.',
)


def get_draft_tensor_names(model_path):
    """Return the checkpoint's draft-head tensor names (those under the 'mtp.' prefix).

    v9 also catches Mistral Large 4's DSpark head, which lives in the same shards as
    the trunk but under the 'mtp_dspark.' prefix.
    """
    names = get_safetensors_tensor_names(model_path)
    return {name for name in names
            if '.mtp.' in name or name.startswith('mtp.') or 'mtp_dspark' in name}


def detect_draft_export(model_path):
    """Decide how (or whether) to export this checkpoint's speculative draft head.

    Returns 'dspark', 'mtp', or None when the checkpoint carries no draft weights.
    """
    # Native Mistral format states the draft config explicitly in params.json, which is
    # more reliable than matching tensor names (Mistral Large 4's DSpark tensors share
    # none of the DeepSeek marker suffixes below).
    try:
        with open(os.path.join(model_path, 'params.json')) as f:
            mtp = json.load(f).get('mtp')
    except (json.JSONDecodeError, IOError):
        mtp = None
    if isinstance(mtp, dict):
        if mtp.get('dspark'):
            return 'dspark'

    draft_names = get_draft_tensor_names(model_path)
    if not draft_names:
        return None

    is_dspark = (
        any('dspark' in name for name in draft_names)
        or any(suffix in name for name in draft_names for suffix in DSPARK_MARKER_SUFFIXES)
    )
    if not is_dspark:
        return 'mtp'

    # --dspark is gated on the architecture in convert_hf_to_gguf.py; if this is a
    # DSpark-shaped head on some other architecture the flag would be rejected outright,
    # and --mtp would fail on the same tensors, so publish no draft at all.
    # (v7 only accepted V4; v8 added V4.1, and the converter routes Mistral Large 4
    # through --dspark as well.)
    if get_architecture(model_path) not in (
            'DeepseekV4ForCausalLM', 'DeepseekV41ForCausalLM', 'MistralLarge4ForConditionalGeneration'):
        return None

    return 'dspark'


# Draft checkpoints shipped as a *separate* checkpoint inside the release, e.g.
# MiniMax-M3.1-Flash's dspark/ folder (own config.json + safetensors, tensors under
# language_model.model.dspark.*, architecture DSparkMiniMaxDraftModel). These never show
# up in the trunk's index, so the 'mtp.' scan above can't see them. The folder name is
# not a standard, so this goes by what is inside: any direct subdirectory with its own
# config.json and safetensors whose architecture names a draft family.
#
# The kind picks the GGUF filename prefix, which is what llama.cpp's sidecar discovery
# keys on (common/download.cpp, common/preset.cpp): dspark- / dflash- / eagle3-.
SUBDIR_DRAFT_KINDS = (
    ('dspark', 'dspark'),
    ('dflash', 'dflash'),
    ('eagle3', 'eagle3'),
    ('eagle', 'eagle3'),
)


def get_architectures(model_path):
    """All architecture names declared by a config, top level and text_config."""
    try:
        with open(os.path.join(model_path, 'config.json')) as f:
            config = json.load(f)
    except (json.JSONDecodeError, IOError):
        return []
    arches = list(config.get('architectures') or [])
    text_config = config.get('text_config')
    if isinstance(text_config, dict):
        arches += text_config.get('architectures') or []
    return arches


def find_subdir_drafts(model_path):
    """Return [(kind, subdir_path, architecture)] for draft checkpoints in subdirectories."""
    drafts = []
    if not os.path.isdir(model_path):
        return drafts
    for entry in sorted(os.listdir(model_path)):
        sub = os.path.join(model_path, entry)
        if entry.startswith('.') or not os.path.isdir(sub):
            continue
        if not os.path.exists(os.path.join(sub, 'config.json')) or not get_safetensors_tensor_names(sub):
            continue
        for arch in get_architectures(sub):
            kind = next((k for marker, k in SUBDIR_DRAFT_KINDS if marker in arch.lower()), None)
            if kind:
                drafts.append((kind, sub, arch))
                break
    return drafts


def get_quant_method(model_path):
    """quant_method from config.json's quantization_config (top level or text_config), or None."""
    try:
        with open(os.path.join(model_path, 'config.json')) as f:
            config = json.load(f)
    except (json.JSONDecodeError, IOError):
        return None
    for cfg in (config, config.get('text_config') or {}):
        qc = cfg.get('quantization_config') if isinstance(cfg, dict) else None
        if isinstance(qc, dict) and qc.get('quant_method'):
            return qc['quant_method']
    return None


def check_model_dir(model_path):
    """Sanity-check a pre-downloaded checkpoint (--model-dir) before any work starts."""
    if not os.path.isdir(model_path):
        print(f"Error: --model-dir {model_path} is not a directory")
        sys.exit(1)
    if not (os.path.exists(os.path.join(model_path, 'config.json'))
            or os.path.exists(os.path.join(model_path, 'params.json'))):
        print(f"Error: no config.json or params.json in {model_path}")
        sys.exit(1)
    # A half-finished copy to the NAS would otherwise fail hours into the conversion.
    index_path = os.path.join(model_path, 'model.safetensors.index.json')
    if os.path.exists(index_path):
        try:
            with open(index_path) as f:
                shards = set(json.load(f).get('weight_map', {}).values())
        except (json.JSONDecodeError, IOError) as e:
            print(f"Error: cannot read {index_path}: {e}")
            sys.exit(1)
        missing = sorted(s for s in shards if not os.path.exists(os.path.join(model_path, s)))
        if missing:
            print(f"Error: {len(missing)}/{len(shards)} shards missing in {model_path} (first: {missing[0]})")
            sys.exit(1)
        print(f"Model dir: {model_path} (all {len(shards)} shards present)")
    else:
        print(f"Model dir: {model_path}")


def prepare_dequantized(base_path, bf16_path, dequantize, dryrun=False):
    """Return the checkpoint dir to convert from, dequantizing first if the format needs it.

    convert_hf_to_gguf.py rejects some quant methods outright (e.g. 'mxfp8'), and only
    after the README is already up. Catch that here, before anything is published.
    """
    method = get_quant_method(base_path)
    if method not in DEQUANT_METHODS:
        return base_path

    if not dequantize:
        print(f"Error: checkpoint uses quant_method '{method}', which convert_hf_to_gguf.py can't read.")
        print("       Re-run with --dequantize, or dequantize by hand first:")
        print(f"       python3 {DEQUANTIZER} --input-hf-path {base_path} --output-bf16-hf-path {bf16_path}")
        sys.exit(1)

    if not os.path.exists(DEQUANTIZER):
        print(f"Error: --dequantize needs {DEQUANTIZER} (set DEQUANTIZER to override)")
        sys.exit(1)

    # The dequantizer resumes: finished shards are skipped, so re-runs are cheap.
    print(f"Checkpoint is '{method}' — dequantizing to BF16 in {bf16_path}")
    run_command([sys.executable, '-I', DEQUANTIZER,
                 '--input-hf-path', base_path, '--output-bf16-hf-path', bf16_path], dryrun)
    return bf16_path


def get_architecture(model_path):
    try:
        with open(os.path.join(model_path, 'config.json')) as f:
            architectures = json.load(f).get('architectures') or []
        return architectures[0] if architectures else None
    except (json.JSONDecodeError, IOError, IndexError):
        return None


def create_readme(output_dir, model_to_download, is_vision=False, dryrun=False):
    readme_path = os.path.join(output_dir, 'README.md')
    pipeline_tag = "image-text-to-text" if is_vision else "text-generation"
    content = f"""---
base_model:
- {model_to_download}
pipeline_tag: {pipeline_tag}
---

[<img src="https://raw.githubusercontent.com/csabakecskemeti/devquasar/main/dq_logo_black-transparent.png" width="200"/>](https://devquasar.com)

'Make knowledge free for everyone'

Quantized version of: [{model_to_download}](https://huggingface.co/{model_to_download})

<a href='https://ko-fi.com/L4L416YX7C' target='_blank'><img height='36' style='border:0px;height:36px;' src='https://storage.ko-fi.com/cdn/kofi6.png?v=6' border='0' alt='Buy Me a Coffee at ko-fi.com' /></a>
"""
    if dryrun:
        print(f"## Would create README.md with pipeline_tag: {pipeline_tag}")
    else:
        with open(readme_path, 'w') as f:
            f.write(content)
        print(f"Created README.md with pipeline_tag: {pipeline_tag}")
    return readme_path


def run_command(command, dryrun=False):
    if dryrun:
        print(f"## Would execute: {' '.join(command)}")
    else:
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error: {e}")
            sys.exit(1)


def run_convert_command(command, dryrun=False):
    """Run convert_hf_to_gguf.py, handling architectures that don't support MTP export.

    Returns True if the requested conversion produced its output, False if it was skipped.

    --dspark is handled the same way as --mtp: if the converter rejects it, skip the
    draft export rather than retrying without the flag.

    The two MTP flags need opposite treatment when the architecture reports
    '--mtp / --no-mtp are not supported' (newer llama.cpp says '--no-nextn'):

      --no-mtp  the architecture has no separate MTP export path, so retry without the
                flag — the trunk model is still what we asked for. Note the result may
                still carry MTP tensors inline: EXAONE MoE, for one, folds them in as a
                trailing layer that llama.cpp loads and then skips. Valid either way.
      --mtp     there is no MTP head to export. Retrying without the flag would convert
                the *whole trunk* into the mtp-prefixed outfile, i.e. a full-size duplicate
                of the main model masquerading as a draft. Skip instead.
    """
    if dryrun:
        print(f"## Would execute: {' '.join(command)}")
        return True

    stderr_lines = []

    def _tee_stderr(pipe):
        for line in pipe:
            sys.stderr.write(line)
            sys.stderr.flush()
            stderr_lines.append(line)

    proc = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
    t = threading.Thread(target=_tee_stderr, args=(proc.stderr,), daemon=True)
    t.start()
    proc.wait()
    t.join()

    if proc.returncode == 0:
        return True

    stderr_text = ''.join(stderr_lines)
    # llama.cpp renamed --no-mtp to --no-nextn (the old spelling still works as an alias),
    # and the error message follows whichever name that version uses - accept both.
    unsupported = re.search(r'--mtp / --no-(?:mtp|nextn) are not supported', stderr_text) is not None

    if '--dspark' in command and '--dspark is only supported for' in stderr_text:
        # Same reasoning as the --mtp case below: never retry without the flag, or the
        # whole trunk would be written to the dspark- outfile.
        print("Note: --dspark not supported for this model — skipping draft export.")
        return False

    if unsupported and '--mtp' in command:
        # No MTP head to export for this architecture. Never retry without the flag:
        # that would write a full copy of the trunk model to the mtp- outfile.
        print("Note: --mtp not supported for this model — skipping MTP draft export.")
        return False

    if unsupported and '--no-mtp' in command:
        fallback = [arg for arg in command if arg != '--no-mtp']
        print("Note: --no-mtp not supported for this model, retrying without the flag...")
        try:
            subprocess.run(fallback, check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error: {e}")
            sys.exit(1)
        return True

    print(f"Error: convert command failed (exit code {proc.returncode})")
    sys.exit(1)


def run_optional_convert(command, dryrun=False):
    """Run a converter call whose failure must not stop the pipeline (subdir drafts).

    Returns True when the output was produced. An unregistered draft architecture is the
    expected failure here - llama.cpp simply has no converter for it yet.
    """
    if dryrun:
        print(f"## Would execute: {' '.join(command)}")
        return True
    result = subprocess.run(command)
    return result.returncode == 0


def export_subdir_drafts(base_path, quantized_dir, model_name, upload_repo, dryrun=False):
    """Convert and upload draft checkpoints that live in subdirectories of the release."""
    drafts = find_subdir_drafts(base_path)
    kinds = [kind for kind, _, _ in drafts]
    for kind, sub, arch in drafts:
        rel = os.path.relpath(sub, base_path)
        # two drafts of one kind would write the same file; keep the prefix, add the folder
        stem = f"{kind}-{model_name}" if kinds.count(kind) == 1 else f"{kind}-{model_name}.{rel}"
        draft_file = os.path.join(quantized_dir, f"{stem}.f16.gguf")
        if not dryrun and os.path.exists(draft_file):
            # same rule as the trunk f16: an existing file was handled by an earlier run
            print(f"✓ Skipping {kind} draft — {draft_file} already exists")
            continue
        print(f"Detected {arch} draft checkpoint in {rel}/ — exporting {kind} draft model...")
        # Draft checkpoints ship no tokenizer and share the target's embeddings/head,
        # so the converter always needs the trunk directory as the target.
        if not run_optional_convert([
            'python3', 'convert_hf_to_gguf.py', sub,
            '--target-model-dir', base_path,
            '--outfile', draft_file, '--outtype', 'f16'
        ], dryrun):
            print(f"Note: convert_hf_to_gguf.py could not convert {arch} ({rel}/) — "
                  "no draft model published.")
            if os.path.exists(draft_file):
                os.remove(draft_file)  # partial output would be skipped as done next run
            continue
        print(f"Uploading {kind} draft model...")
        run_command(['hf', 'upload', upload_repo, draft_file], dryrun)
        print(f"Uploaded: {draft_file}")


def run_smoke_test(model_file, dryrun=False):
    print(f"\n=== Smoke test: {os.path.basename(model_file)} ===")
    command = ['./build/bin/llama-simple', '-m', model_file, '-ngl', '0', '-n', '32']
    if dryrun:
        print(f"## Would execute: {' '.join(command)}")
        return
    try:
        subprocess.run(command, check=True)
        print("Smoke test PASSED")
    except subprocess.CalledProcessError as e:
        print(f"Smoke test FAILED: {e}")


def _upload_worker(command, error_holder):
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as e:
        error_holder.append(e)


def _join_and_check(thread, error_holder):
    thread.join()
    if error_holder:
        print(f"Upload error: {error_holder[-1]}")
        sys.exit(1)


def _delete_target(target):
    if os.path.isfile(target):
        os.remove(target)
        print(f"Deleted {target}")
    elif os.path.isdir(target):
        shutil.rmtree(target)
        print(f"Deleted directory {target}")


def quantize_and_upload(input_file, output_dir, upload_repo, temp_storage,
                        dryrun=False, delete_after_upload=True, quant_types=None,
                        allow_requantize=False):
    if quant_types is None:
        quant_types = DEFAULT_QUANT_TYPES

    prev_thread = None
    prev_error_holder = []
    pending_delete = []

    for quant_type in quant_types:
        output_file = os.path.join(output_dir, f"{os.path.basename(input_file)}.{quant_type}.gguf")
        print(f"\n=== Quantizing {quant_type} ===")

        quant_cmd = ['./build/bin/llama-quantize']
        if allow_requantize:
            quant_cmd.append('--allow-requantize')
        quant_cmd += [input_file, output_file, quant_type]
        run_command(quant_cmd, dryrun)

        # Determine upload target; split if file exceeds max size
        upload_target = output_file
        file_size = 0

        if not dryrun:
            file_size = os.path.getsize(output_file)
            if file_size > MAX_FILE_SIZE:
                split_dir = os.path.join(output_dir, f"{quant_type}_split")
                os.makedirs(split_dir, exist_ok=True)
                run_command([
                    './build/bin/llama-gguf-split', '--split', '--split-max-size', '14G',
                    output_file, f"{split_dir}/{os.path.basename(output_file)}"
                ], dryrun)
                os.remove(output_file)
                print(f"Split and removed original: {output_file}")
                upload_target = split_dir
                file_size = sum(
                    os.path.getsize(os.path.join(split_dir, fn))
                    for fn in os.listdir(split_dir)
                )

        # Wait for previous upload thread, then clean up its files
        if prev_thread is not None:
            print("Waiting for previous upload to complete...")
            _join_and_check(prev_thread, prev_error_holder)
            prev_thread = None
            if delete_after_upload:
                for t in pending_delete:
                    _delete_target(t)
            pending_delete = []

        # Start upload — each quant type goes into its own folder in the repo
        print(f"Uploading {quant_type}...")
        if os.path.isdir(upload_target) or (dryrun and upload_target.endswith('_split')):
            path_in_repo = f"{quant_type}/"
        else:
            path_in_repo = f"{quant_type}/{os.path.basename(upload_target)}"
        upload_cmd = ['hf', 'upload', upload_repo, upload_target, path_in_repo]

        if dryrun:
            # In dryrun, upload_target is always a file path (no split dir created)
            path_in_repo = f"{quant_type}/{os.path.basename(upload_target)}"
            upload_cmd = ['hf', 'upload', upload_repo, upload_target, path_in_repo]
            print(f"## Would execute: {' '.join(upload_cmd)}")
            if delete_after_upload:
                print(f"## Would delete: {upload_target}")
            continue

        curr_error_holder = []
        curr_thread = threading.Thread(
            target=_upload_worker,
            args=(upload_cmd, curr_error_holder),
            daemon=True
        )
        curr_thread.start()

        # Decide: overlap next quant with this upload, or wait?
        free = get_free_space(temp_storage)
        if file_size > 0 and free > SPACE_MULTIPLIER * file_size:
            print(f"  Free: {fmt_bytes(free)} — overlapping next quant with this upload")
            pending_delete.append(upload_target)
            prev_thread = curr_thread
            prev_error_holder = curr_error_holder
        else:
            print(f"  Free: {fmt_bytes(free)} — waiting for upload to finish before next quant")
            _join_and_check(curr_thread, curr_error_holder)
            if delete_after_upload:
                _delete_target(upload_target)

    # Wait for the final upload thread and clean up
    if prev_thread is not None:
        print("Waiting for final upload to complete...")
        _join_and_check(prev_thread, prev_error_holder)
        if delete_after_upload:
            for t in pending_delete:
                _delete_target(t)


def do_keepquant(input_file, output_dir, upload_repo, keepquant_type, dryrun=False, allow_requantize=False):
    output_file = os.path.join(output_dir, f"{os.path.basename(input_file)}.{keepquant_type}.gguf")
    print(f"\n=== Keep-quant: {keepquant_type} ===")
    quant_cmd = ['./build/bin/llama-quantize']
    if allow_requantize:
        quant_cmd.append('--allow-requantize')
    quant_cmd += [input_file, output_file, keepquant_type]
    run_command(quant_cmd, dryrun)

    # Split if too large — keep the split dir locally (not deleted after upload)
    kept_path = output_file
    if not dryrun:
        file_size = os.path.getsize(output_file)
        if file_size > MAX_FILE_SIZE:
            split_dir = os.path.join(output_dir, f"{keepquant_type}_split")
            os.makedirs(split_dir, exist_ok=True)
            run_command([
                './build/bin/llama-gguf-split', '--split', '--split-max-size', '14G',
                output_file, f"{split_dir}/{os.path.basename(output_file)}"
            ], dryrun)
            os.remove(output_file)
            print(f"Split and removed original: {output_file}")
            kept_path = split_dir

    print(f"Uploading {keepquant_type}...")
    if os.path.isdir(kept_path):
        path_in_repo = f"{keepquant_type}/"
    else:
        path_in_repo = f"{keepquant_type}/{os.path.basename(kept_path)}"
    run_command(['hf', 'upload', upload_repo, kept_path, path_in_repo], dryrun)
    print(f"Kept locally: {kept_path}")
    return kept_path


def check_completed_quants(upload_repo, quant_types):
    """Query HF repo and return set of quant types that are already fully uploaded."""
    try:
        from huggingface_hub import list_repo_files
    except ImportError:
        print("Warning: huggingface_hub not installed — cannot check remote status, will re-run all quants")
        return set()

    print(f"\nChecking {upload_repo} for already-completed quants...")
    try:
        all_files = list(list_repo_files(upload_repo))
    except Exception as e:
        print(f"Warning: could not fetch repo files ({e}) — will re-run all quants")
        return set()

    part_re = re.compile(r'-(\d{5})-of-(\d{5})\.gguf$', re.IGNORECASE)
    completed = set()

    for qt in quant_types:
        folder_prefix = f"{qt}/"
        folder_files = [f for f in all_files if f.startswith(folder_prefix) and f.endswith('.gguf')]

        if not folder_files:
            print(f"  {qt}: not found on HF — will quantize")
            continue

        parts = [(m.group(1), m.group(2)) for f in folder_files if (m := part_re.search(f))]
        if parts:
            total = int(parts[0][1])
            found = len(parts)
            if found >= total:
                print(f"  {qt}: complete ({found}/{total} parts)")
                completed.add(qt)
            else:
                print(f"  {qt}: incomplete ({found}/{total} parts) — will re-run")
        else:
            print(f"  {qt}: complete (single file)")
            completed.add(qt)

    print()
    return completed


def download_and_convert_model(model_to_download, temp_storage, upload_repo,
                                upload_only=False, dryrun=False, delete_after_upload=True,
                                no_download=False, quantize_only=False,
                                keepquant=None, smoketest=False, quant_types=None,
                                continue_mode=False, mxfp4=False, dequantize=False,
                                mistral_format=None, model_dir=None):
    model_org = model_to_download.split('/')[0]
    model_name = model_to_download.split('/')[-1]
    model_name = f"{model_org}.{model_name}"

    temp_storage = os.path.expanduser(temp_storage)
    # With --model-dir the checkpoint is read in place; all outputs still go to temp_storage.
    base_path = model_dir or os.path.join(temp_storage, model_name)

    if continue_mode:
        no_download = True  # never re-download in continue mode

    if not no_download and not upload_only and not model_dir:
        run_command(['hf', 'download', '--local-dir', base_path, model_to_download], dryrun)

    # Before the README upload: a checkpoint the converter can't read should fail here,
    # not after the repo already exists on HF.
    if not upload_only and not no_download:
        bf16_path = os.path.join(temp_storage, f"{model_name}-BF16")
        base_path = prepare_dequantized(base_path, bf16_path, dequantize, dryrun)

    is_vision = is_vision_model(base_path)
    if is_vision:
        print(f"Detected vision model: {model_name}")

    # None = not forced on the command line, decide from the checkpoint.
    if mistral_format is None:
        mistral_format = is_mistral_format_checkpoint(base_path)
        if mistral_format:
            print("Native Mistral format detected (params.json + consolidated shards) — "
                  "conversion will use --mistral-format")

    quantized_dir = os.path.join(temp_storage, f"{model_name}{UPLOAD_SUFFIX}")
    os.makedirs(quantized_dir, exist_ok=True)

    if not continue_mode:
        readme_path = create_readme(quantized_dir, model_to_download, is_vision=is_vision, dryrun=dryrun)
        print("Uploading README.md...")
        run_command(['hf', 'upload', upload_repo, readme_path], dryrun)
        print(f"Uploaded: {readme_path}")

    converted_gguf_file = os.path.join(temp_storage, f"{model_name}.f16.gguf")
    # v7 skipped mmproj and draft export whenever the trunk f16 already existed, so a draft
    # added later (or a run that stopped after the trunk) never got one. Each artifact now
    # checks its own output file.
    if not upload_only and not no_download:
        if is_vision:
            mmproj_file = os.path.join(quantized_dir, f"mmproj-{model_name}.f16.gguf")
            if not dryrun and os.path.exists(mmproj_file):
                print(f"✓ Skipping mmproj — {mmproj_file} already exists")
            else:
                mmproj_command = [
                    'python3', 'convert_hf_to_gguf.py', base_path,
                    '--outfile', mmproj_file, '--outtype', 'f16', '--mmproj'
                ]
                # In mistral format the mmproj pass routes to the Pixtral converter,
                # which reads the vision config from params.json.
                if mistral_format:
                    mmproj_command.append('--mistral-format')
                run_command(mmproj_command, dryrun)
                print("Uploading mmproj...")
                run_command(['hf', 'upload', upload_repo, mmproj_file], dryrun)
                print(f"Uploaded: {mmproj_file}")

        converted_done_file = converted_gguf_file + '.done'
        if not dryrun and os.path.exists(converted_gguf_file) and os.path.exists(converted_done_file):
            print(f"✓ Skipping conversion — {converted_gguf_file} already exists")
        else:
            if not dryrun and os.path.exists(converted_gguf_file):
                print(f"Existing {converted_gguf_file} is incomplete — reconverting")
            trunk_command = ['python3', 'convert_hf_to_gguf.py', base_path,
                             '--outfile', converted_gguf_file, '--outtype', 'f16']
            if mistral_format:
                # The mistral-format architectures don't implement the --mtp/--no-mtp
                # flags (supports_mtp_export is False across the family), and Mistral
                # Large 4's converter drops its mtp_dspark.* tensors from the trunk on
                # its own — the draft is exported separately below. So no --no-mtp.
                trunk_command.append('--mistral-format')
            else:
                trunk_command.append('--no-mtp')
            run_convert_command(trunk_command, dryrun)
            if not dryrun:
                open(converted_done_file, 'w').close()

        draft_kind = detect_draft_export(base_path)
        if draft_kind is None and get_draft_tensor_names(base_path):
            print("Draft weights present in the checkpoint but no converter flag supports "
                  "their layout on this architecture — no draft model published.")
        elif draft_kind is not None:
            draft_file = os.path.join(quantized_dir, f"{draft_kind}-{model_name}.f16.gguf")
            if not dryrun and os.path.exists(draft_file):
                print(f"✓ Skipping {draft_kind} draft — {draft_file} already exists")
            else:
                draft_command = [
                    'python3', 'convert_hf_to_gguf.py', base_path,
                    '--outfile', draft_file, '--outtype', 'f16', f'--{draft_kind}'
                ]
                if mistral_format:
                    draft_command.append('--mistral-format')
                if draft_kind == 'dspark':
                    # --dspark reads only the draft tensors, so it needs the target model's
                    # tokenizer and hparams pointed at explicitly. For DeepSeek-V4 and
                    # Mistral Large 4 the draft lives in the same repo as the trunk, so
                    # that's the same directory.
                    draft_command += ['--target-model-dir', base_path]

                label = 'DSpark' if draft_kind == 'dspark' else 'MTP'
                print(f"Detected {label} draft weights in source checkpoint — exporting draft model...")
                exported = run_convert_command(draft_command, dryrun)
                if exported:
                    print(f"Uploading {label} draft model...")
                    run_command(['hf', 'upload', upload_repo, draft_file], dryrun)
                    print(f"Uploaded: {draft_file}")
                else:
                    print(f"{label} weights present in the checkpoint but the converter drops them "
                          "for this architecture — no draft model published.")

        export_subdir_drafts(base_path, quantized_dir, model_name, upload_repo, dryrun)

    if not upload_only:
        base_quant_types = quant_types or DEFAULT_QUANT_TYPES

        # Apply --mxfp4 BEFORE the keepquant exclusion below. If it were applied after,
        # `--mxfp4 --keepquant MXFP4_MOE` would re-add MXFP4_MOE to the main loop after it
        # had been excluded, quantizing this (very large) type twice.
        if mxfp4 and 'MXFP4_MOE' not in base_quant_types:
            base_quant_types = ['MXFP4_MOE'] + base_quant_types

        # Exclude the keepquant type from the main loop — handled exclusively by do_keepquant.
        effective_quant_types = [qt for qt in base_quant_types if qt != keepquant]
        if keepquant and keepquant in base_quant_types:
            print(f"Note: {keepquant} excluded from main loop — will be handled by --keepquant step")

        active_keepquant = keepquant  # may be cleared if already complete in continue mode

        if continue_mode:
            types_to_check = effective_quant_types + ([keepquant] if keepquant else [])
            completed = check_completed_quants(upload_repo, types_to_check)
            effective_quant_types = [qt for qt in effective_quant_types if qt not in completed]
            if keepquant and keepquant in completed:
                print(f"  {keepquant}: already complete on HF — skipping keepquant step")
                active_keepquant = None
            if not effective_quant_types and not active_keepquant:
                print("All requested quants are already complete on HF. Nothing to do.")
                return
            if effective_quant_types:
                print(f"Remaining quants to run: {', '.join(effective_quant_types)}")

        quantize_and_upload(
            converted_gguf_file, quantized_dir, upload_repo, temp_storage,
            dryrun=dryrun, delete_after_upload=delete_after_upload,
            quant_types=effective_quant_types, allow_requantize=mxfp4
        )

        if active_keepquant:
            kept_path = do_keepquant(
                converted_gguf_file, quantized_dir, upload_repo, active_keepquant,
                dryrun=dryrun, allow_requantize=mxfp4
            )
            if smoketest and active_keepquant:
                # If split, pick the first shard for the smoke test
                if os.path.isdir(kept_path):
                    shards = sorted(f for f in os.listdir(kept_path) if f.endswith('.gguf'))
                    smoke_file = os.path.join(kept_path, shards[0]) if shards else kept_path
                else:
                    smoke_file = kept_path
                run_smoke_test(smoke_file, dryrun=dryrun)


def print_help():
    print("Usage: python quantizer_v11.py <model_to_download> [<temp_storage>] [<upload_repo>] [--model-dir PATH]")
    print()
    print("Positional arguments:")
    print("  model_to_download   HuggingFace model id, e.g. SomeOrg/SomeModel")
    print("  temp_storage        Local path for downloads and work files")
    print(f"                      (default: {DEFAULT_TEMP_STORAGE})")
    print("  upload_repo         HuggingFace repo to upload to")
    print(f"                      (default: {UPLOAD_PREFIX}/<org>.<model>{UPLOAD_SUFFIX})")
    print()
    print("Optional flags:")
    print("  -h/--help                  Show this help message")
    print("  --continue                 Resume a previous run: skip download/conversion/README,")
    print("                             check HF repo for completed quants, run only missing ones")
    print("  --upload-only              Skip download and conversion, only upload")
    print("  --no-download              Skip download step (use existing local files)")
    print("  --quantize-only            Skip upload, only quantize")
    print("  --not-delete-after-upload  Keep quant files after upload")
    print("  --dryrun                   Print what would happen without executing")
    print()
    print("  --model-dir/-md PATH       Use an already-downloaded checkpoint (e.g. on the NAS)")
    print("                             instead of downloading. It is read in place, never")
    print("                             written to; GGUFs and quants still go to temp_storage.")
    print("                             model_to_download is still needed for the README")
    print("                             base_model and the default upload repo name.")
    print("                             Example: -md ~/NAS/tresor/huggingface/hf-safetensors/org/Model")
    print()
    print("  --targetquants/-tq LIST    Comma-separated quant shorthand numbers to run")
    print(f"                             Numbers: {', '.join(f'{k}={v}' for k, v in sorted(QUANT_MAP.items()))}")
    print("                             Example: -tq 2,3,5  or  -tq [2,4,8]")
    print(f"                             Default: all ({', '.join(DEFAULT_QUANT_TYPES)})")
    print()
    print("  --keepquant/-kq TYPE       Re-run and keep this quant type at the end")
    print("                             (uploaded but not deleted; use for spot-checking)")
    print("                             Example: --keepquant Q3_K_M  or  -kq Q4_K_M")
    print()
    print("  --smoketest/-st            Run a single-prompt CPU inference test via")
    print("                             llama-simple on the --keepquant file")
    print("                             Requires --keepquant to be set")
    print()
    print("  --bwlimit/-bw RATE         Cap download AND upload bandwidth so the box stays")
    print("                             usable while quantizing. Units: bare number or k/M/G")
    print("                             = bytes/s, or an explicit bit unit (mbit, mbps).")
    print("                             Example: -bw 20M  or  -bw 500k  or  -bw 80mbit")
    print("  --bwlimit-down RATE        Override the download cap only")
    print("  --bwlimit-up RATE          Override the upload cap only")
    print()
    print("  --mxfp4                    Add MXFP4_MOE as the first quant type to produce")
    print("                             (use for models like DeepSeek-V4 whose experts are")
    print("                             natively MXFP4 — experts stay mxfp4, rest is quantized)")
    print()
    print("  --dequantize               Checkpoint uses a quant method the converter can't read")
    print(f"                             ({', '.join(DEQUANT_METHODS)}): dequantize to BF16 first into")
    print("                             <temp_storage>/<org>.<model>-BF16 (resumable). Without it")
    print("                             such checkpoints stop before anything is uploaded.")
    print()
    print("  --mistral-format           Convert with --mistral-format (native Mistral releases:")
    print("                             params.json + consolidated-*.safetensors + tekken.json,")
    print("                             e.g. Mistral Large 4). Detected automatically when the")
    print("                             checkpoint is in that format, so usually not needed.")
    print()
    print("Draft models are exported automatically when the release has them: in-checkpoint")
    print("NextN/MTP (mtp-) heads, DeepSeek DSpark (dspark-) heads, Mistral Large 4's")
    print("mtp_dspark.* head (also dspark-), and draft checkpoints in a subdirectory")
    print("(e.g. MiniMax-M3's dspark/), named by architecture: dspark-/dflash-/eagle3-.")
    print()
    print(f"Runs from the llama.cpp checkout at {LLAMA_CPP_DIR} (override with LLAMA_CPP_DIR).")


if __name__ == "__main__":
    if '-h' in sys.argv or '--help' in sys.argv:
        print_help()
        sys.exit(0)

    # relative --model-dir paths resolve against the launch directory, not LLAMA_CPP_DIR
    launch_cwd = os.getcwd()

    # convert_hf_to_gguf.py and ./build/bin/* are called relative to llama.cpp
    if not os.path.exists('convert_hf_to_gguf.py'):
        if not os.path.exists(os.path.join(LLAMA_CPP_DIR, 'convert_hf_to_gguf.py')):
            print(f"Error: no convert_hf_to_gguf.py in the current directory or {LLAMA_CPP_DIR}")
            print("       (set LLAMA_CPP_DIR to your llama.cpp checkout)")
            sys.exit(1)
        os.chdir(LLAMA_CPP_DIR)
        print(f"Working directory: {LLAMA_CPP_DIR}")

    acquire_lock()

    upload_only = '--upload-only' in sys.argv
    dryrun = '--dryrun' in sys.argv
    delete_after_upload = '--not-delete-after-upload' not in sys.argv
    no_download = '--no-download' in sys.argv
    quantize_only = '--quantize-only' in sys.argv
    smoketest = '--smoketest' in sys.argv or '-st' in sys.argv
    continue_mode = '--continue' in sys.argv
    mxfp4 = '--mxfp4' in sys.argv
    dequantize = '--dequantize' in sys.argv
    # True when forced on the command line; None lets the run decide from the checkpoint.
    mistral_format = True if '--mistral-format' in sys.argv else None

    def _parse_value_flag(*flags):
        for flag in flags:
            if flag in sys.argv:
                idx = sys.argv.index(flag)
                if idx + 1 < len(sys.argv):
                    return sys.argv[idx + 1]
                print(f"Error: {flag} requires a value argument")
                sys.exit(1)
        return None

    bwlimit_raw = _parse_value_flag('--bwlimit', '-bw')
    bwdown_raw = _parse_value_flag('--bwlimit-down') or bwlimit_raw
    bwup_raw = _parse_value_flag('--bwlimit-up') or bwlimit_raw
    down_rate = parse_rate(bwdown_raw) if bwdown_raw else None
    up_rate = parse_rate(bwup_raw) if bwup_raw else None

    model_dir = _parse_value_flag('--model-dir', '-md')
    if model_dir:
        model_dir = os.path.normpath(os.path.join(launch_cwd, os.path.expanduser(model_dir)))
        check_model_dir(model_dir)

    keepquant = _parse_value_flag('--keepquant', '-kq')
    targetquants_raw = _parse_value_flag('--targetquants', '-tq')
    quant_types = parse_targetquants(targetquants_raw) if targetquants_raw else None

    if smoketest and not keepquant:
        print("Error: --smoketest/-st requires --keepquant/-kq <TYPE> to have a model file to test.")
        sys.exit(1)

    if quant_types:
        print(f"Target quants: {', '.join(quant_types)}")

    known_flags = {
        '--upload-only', '--dryrun', '--not-delete-after-upload',
        '--no-download', '--quantize-only', '--smoketest', '-st', '--continue',
        '--mxfp4', '--dequantize', '--mistral-format', '-h', '--help'
    }
    value_flags = {'--keepquant', '-kq', '--targetquants', '-tq',
                   '--bwlimit', '-bw', '--bwlimit-down', '--bwlimit-up',
                   '--model-dir', '-md'}
    sys_argv = []
    skip_next = False
    for arg in sys.argv:
        if skip_next:
            skip_next = False
            continue
        if arg in value_flags:
            skip_next = True
            continue
        if arg not in known_flags:
            sys_argv.append(arg)

    if len(sys_argv) < 2 or len(sys_argv) > 4:
        print_help()
        sys.exit(1)

    model_to_download = sys_argv[1]
    temp_storage = sys_argv[2] if len(sys_argv) > 2 else DEFAULT_TEMP_STORAGE
    model_org = model_to_download.split('/')[0]
    model_name_short = model_to_download.split('/')[-1]
    upload_repo = sys_argv[3] if len(sys_argv) > 3 else f"{UPLOAD_PREFIX}/{model_org}.{model_name_short}{UPLOAD_SUFFIX}"

    print(f"Free space on {temp_storage}: {fmt_bytes(get_free_space(temp_storage))}")

    if down_rate or up_rate:
        start_bandwidth_limit(down_rate or UNLIMITED_RATE, up_rate or UNLIMITED_RATE, dryrun)

    download_and_convert_model(
        model_to_download, temp_storage, upload_repo,
        upload_only=upload_only, dryrun=dryrun,
        delete_after_upload=delete_after_upload, no_download=no_download,
        quantize_only=quantize_only, keepquant=keepquant, smoketest=smoketest,
        quant_types=quant_types, continue_mode=continue_mode, mxfp4=mxfp4,
        dequantize=dequantize, mistral_format=mistral_format, model_dir=model_dir
    )
