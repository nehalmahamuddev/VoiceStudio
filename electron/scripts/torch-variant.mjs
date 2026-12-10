import { execFile, execFileSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, realpathSync } from 'node:fs';
import { basename, join, win32 } from 'node:path';

/**
 * Whether an NVIDIA driver is installed. File checks only (no subprocess), and
 * deliberately generous: a false positive costs one avoidable GPU-wheel
 * download, a false negative would silently strand a GPU host on CPU torch.
 */
export function nvidiaDriverPresent(
  platform = process.platform,
  exists = existsSync,
  env = process.env,
) {
  if (platform === 'win32') {
    const root = env.SystemRoot || env.windir || 'C:\\Windows';
    return (
      ['nvcuda.dll', 'nvml.dll', 'nvidia-smi.exe'].some((name) =>
        exists(join(root, 'System32', name)),
      ) || exists('C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe')
    );
  }
  if (platform !== 'linux') return false;
  return [
    '/proc/driver/nvidia/version',
    '/dev/nvidiactl',
    '/usr/lib/wsl/lib/libcuda.so.1',
    '/usr/lib/x86_64-linux-gnu/libcuda.so.1',
    '/usr/lib64/libcuda.so.1',
    '/usr/lib/libcuda.so.1',
    '/lib/x86_64-linux-gnu/libcuda.so.1',
    '/usr/local/nvidia/lib64/libcuda.so.1',
    '/usr/bin/nvidia-smi',
  ].some((path) => exists(path));
}

/** Probe the driver before installing torch; no Python or GPU libraries needed. */
export async function hasNvidiaGpu({
  env = process.env,
  platform = process.platform,
  exists = existsSync,
  run = execFile,
} = {}) {
  if (nvidiaDriverPresent(platform, exists, env)) return true;
  return new Promise((resolve) => {
    run(
      'nvidia-smi',
      ['--query-gpu=name', '--format=csv,noheader'],
      { env, timeout: 5_000, windowsHide: true, maxBuffer: 64 * 1024 },
      (error, stdout) => resolve(!error && Boolean(stdout.trim())),
    );
  });
}

/**
 * PyTorch's CUDA 12.8+ builds ship no kernels below compute capability 7.0
 * (Maxwell/Pascal), and its CUDA 12.6 builds still cover sm_50 and up. A
 * legacy card therefore needs the cu126 wheels; Kepler (3.x) is in neither.
 */
export const LEGACY_CUDA_MIN_CC = 5.0;
export const LEGACY_CUDA_MAX_CC = 7.0;
/** CUDA 12.x minor-version compatibility starts at this driver branch (525.60 / 527.41). */
export const LEGACY_CUDA_MIN_DRIVER = 525;

/**
 * Decide from `nvidia-smi --query-gpu=compute_cap,driver_version --format=csv,noheader`
 * output whether every NVIDIA card is a pre-Volta one the cu126 wheels can drive.
 * Mixed hosts keep the default build: it drives the newest card, which cu126 may not
 * (Blackwell), and the older card is no worse off than before.
 */
export function legacyNvidiaFromSmi(output) {
  const rows = String(output || '')
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => line.split(',').map((part) => part.trim()));
  if (!rows.length) return { legacy: false, reason: 'no NVIDIA card reported' };
  const caps = rows.map(([cc]) => Number.parseFloat(cc));
  const drivers = rows.map(([, driver]) => Number.parseFloat(driver));
  if (caps.some((cc) => !Number.isFinite(cc))) {
    return { legacy: false, reason: 'compute capability not reported' };
  }
  const highest = Math.max(...caps);
  const lowest = Math.min(...caps);
  if (highest >= LEGACY_CUDA_MAX_CC) return { legacy: false, reason: 'a card is Volta or newer' };
  if (lowest < LEGACY_CUDA_MIN_CC) {
    return { legacy: false, reason: `compute capability ${lowest.toFixed(1)} is below 5.0` };
  }
  const driver = Math.min(...drivers);
  if (!Number.isFinite(driver) || driver < LEGACY_CUDA_MIN_DRIVER) {
    return {
      legacy: false,
      reason: `driver ${rows[0][1] ?? 'unknown'} is older than ${LEGACY_CUDA_MIN_DRIVER}`,
    };
  }
  return { legacy: true, reason: `compute capability ${highest.toFixed(1)}, driver ${driver}` };
}

let legacyProbeCache;
let legacyProbePending;
/**
 * `nvidia-smi` on PATH, or on Windows the driver's own copy (System32, then NVSMI)
 * when PATH lacks it: the same places `nvidiaDriverPresent` recognises.
 */
export function nvidiaSmiCommand(
  platform = process.platform,
  exists = existsSync,
  env = process.env,
) {
  if (platform !== 'win32') return 'nvidia-smi';
  const root = env.SystemRoot || env.windir || 'C:\\Windows';
  const candidates = [
    win32.join(root, 'System32', 'nvidia-smi.exe'),
    'C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvidia-smi.exe',
  ];
  return candidates.find((path) => exists(path)) ?? 'nvidia-smi';
}

const SMI_ARGS = ['--query-gpu=compute_cap,driver_version', '--format=csv,noheader'];
const SMI_OPTIONS = { timeout: 5_000, windowsHide: true, encoding: 'utf8', maxBuffer: 64 * 1024 };
const SMI_FAILED = {
  legacy: false,
  reason: 'nvidia-smi could not report compute capability',
};

/**
 * Non-blocking probe for the main process: fills the cache the synchronous
 * `legacyNvidiaCard` reads, so startup never spawns `nvidia-smi` on the main
 * thread. Idempotent; never rejects. Call only when an NVIDIA driver is present.
 */
export function primeLegacyNvidiaProbe({ run = execFile, cache = true } = {}) {
  if (cache && legacyProbeCache) return Promise.resolve(legacyProbeCache);
  if (cache && legacyProbePending) return legacyProbePending;
  const pending = new Promise((resolve) => {
    try {
      run(nvidiaSmiCommand(), SMI_ARGS, SMI_OPTIONS, (error, stdout) =>
        resolve(error ? SMI_FAILED : legacyNvidiaFromSmi(stdout)),
      );
    } catch {
      resolve(SMI_FAILED);
    }
  }).then((result) => {
    if (cache) legacyProbeCache = result;
    return result;
  });
  if (cache) legacyProbePending = pending;
  return pending;
}

/** Test hook: forget the cached probe. */
export function resetLegacyNvidiaProbe() {
  legacyProbeCache = undefined;
  legacyProbePending = undefined;
}

/** Reads the primed cache; spawns `nvidia-smi` synchronously only when never primed (scripts, tests). */
export function legacyNvidiaCard({ run = execFileSync, cache = true } = {}) {
  if (cache && legacyProbeCache) return legacyProbeCache;
  let result;
  try {
    const out = run(nvidiaSmiCommand(), SMI_ARGS, SMI_OPTIONS);
    result = legacyNvidiaFromSmi(out);
  } catch {
    // Old nvidia-smi without compute_cap, or no binary: keep the default build.
    result = SMI_FAILED;
  }
  if (cache) legacyProbeCache = result;
  return result;
}

const WIN_DISPLAY_CLASS_KEY =
  'HKLM\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}';
const INTEL_IGPU_BDF = '0000:00:02.0';
const TWO_GIB = 2 * 1024 ** 3;
const REG_OPTIONS = { timeout: 5_000, windowsHide: true, encoding: 'utf8', maxBuffer: 256 * 1024 };

/**
 * Whether an Intel oneAPI Level Zero / DRM render driver is present. File checks
 * only (no subprocess), gating the heavier hardware inspection below.
 */
export function intelXpuDriverPresent(
  platform = process.platform,
  exists = existsSync,
  env = process.env,
) {
  if (platform === 'win32') {
    const root = env.SystemRoot || env.windir || 'C:\\Windows';
    return exists(join(root, 'System32', 'ze_loader.dll'));
  }
  if (platform !== 'linux') return false;
  return exists('/dev/dri/renderD128') || exists('/sys/class/drm');
}

function parseRegistryQword(type, raw) {
  const value = String(raw || '').trim();
  if (!value) return 0;
  if (type === 'REG_QWORD' || type === 'REG_DWORD') {
    const parsed = Number.parseInt(value, value.toLowerCase().startsWith('0x') ? 16 : 10);
    return Number.isFinite(parsed) && parsed > 0 ? parsed : 0;
  }
  if (type === 'REG_BINARY' && /^[0-9a-f]+$/i.test(value) && value.length <= 16 && value.length % 2 === 0) {
    // Little-endian hex bytes from older Windows graphics drivers.
    let bytes = 0n;
    for (let i = value.length - 2; i >= 0; i -= 2) {
      bytes = (bytes << 8n) | BigInt(Number.parseInt(value.slice(i, i + 2), 16));
    }
    return Number(bytes);
  }
  return 0;
}

function parseRegQueryBlocks(output) {
  const bySubkey = new Map();
  let current = null;
  for (const rawLine of String(output || '').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    if (line.toUpperCase().startsWith('HKEY_LOCAL_MACHINE\\')) {
      const subkey = line.split('\\').pop() || '';
      current = /^\d+$/.test(subkey) ? subkey : null;
      if (current && !bySubkey.has(current)) bySubkey.set(current, {});
      continue;
    }
    if (!current) continue;
    const match = /^(\S+)\s+(REG_[A-Z0-9_]+)\s+(.*)$/.exec(line);
    if (!match) continue;
    bySubkey.get(current)[match[1]] = { type: match[2], value: match[3].trim() };
  }
  return bySubkey;
}

function isIntelArcName(name) {
  const lower = String(name || '').toLowerCase();
  return lower.includes('intel') && (lower.includes(' arc') || lower.includes('(tm) arc') || lower.includes('arc(') || lower.includes('arc '));
}

/**
 * Decide from `reg query` output on Windows' Display adapter class whether a
 * PyTorch-XPU-capable Intel Arc GPU is installed (discrete >= 2 GiB VRAM, or
 * an Intel Arc GPU such as Alchemist/Battlemage/Core Ultra Arc). Plain Intel
 * UHD/Iris integrated graphics return `{ supported: false }`.
 */
export function parseIntelXpuWindowsRegistry(matchingOut, descOut, memOut) {
  const adapters = new Map();
  for (const output of [matchingOut, descOut, memOut]) {
    for (const [subkey, fields] of parseRegQueryBlocks(output)) {
      adapters.set(subkey, { ...(adapters.get(subkey) || {}), ...fields });
    }
  }
  let fallbackArc;
  for (const fields of adapters.values()) {
    const matching = String(fields.MatchingDeviceId?.value || '').toUpperCase();
    if (!matching.includes('VEN_8086')) continue;
    const name = String(fields.DriverDesc?.value || '').trim();
    const mem = fields['HardwareInformation.qwMemorySize'];
    const vramBytes = mem ? parseRegistryQword(mem.type, mem.value) : 0;
    const discrete = vramBytes >= TWO_GIB;
    if (discrete) {
      return {
        supported: true,
        gpu: name || 'Intel Arc GPU',
        reason: `discrete Intel GPU (${Math.round(vramBytes / 1024 ** 3)} GB)`,
      };
    }
    if (isIntelArcName(name) && !fallbackArc) {
      fallbackArc = { supported: true, gpu: name, reason: 'Intel Arc GPU' };
    }
  }
  return fallbackArc ?? { supported: false, reason: 'no Intel Arc GPU found' };
}

/**
 * Inspect Linux `/sys/class/drm` for a discrete Intel Arc GPU (PCI vendor
 * `0x8086` not at the integrated `0000:00:02.0` address, or >= 2 GiB VRAM, or
 * named Arc). Never throws.
 */
export function detectIntelXpuLinux(
  drmRoot = '/sys/class/drm',
  { readdir = readdirSync, readFile = readFileSync, realpath = realpathSync } = {},
) {
  let entries;
  try {
    entries = readdir(drmRoot).sort();
  } catch {
    return { supported: false, reason: 'no DRM sysfs entries' };
  }
  const readText = (path) => {
    try {
      return String(readFile(path, 'utf8')).trim();
    } catch {
      return '';
    }
  };
  let fallbackArc;
  for (const entry of entries) {
    if (!/^card\d+$/.test(entry)) continue;
    const dev = join(drmRoot, entry, 'device');
    const vendor = readText(join(dev, 'vendor')).toLowerCase().replace(/^0x/, '');
    if (vendor !== '8086') continue;
    const name = readText(join(dev, 'product_name')) || 'Intel Arc GPU';
    const rawVram = readText(join(dev, 'mem_info_vram_total'));
    const vramBytes = /^\d+$/.test(rawVram) ? Number(rawVram) : 0;
    let bdf = INTEL_IGPU_BDF;
    try {
      bdf = basename(realpath(dev));
    } catch {
      bdf = INTEL_IGPU_BDF;
    }
    if (vramBytes >= TWO_GIB || bdf !== INTEL_IGPU_BDF) {
      return { supported: true, gpu: name, reason: `discrete Intel GPU (${bdf})` };
    }
    if (isIntelArcName(name) && !fallbackArc) {
      fallbackArc = { supported: true, gpu: name, reason: 'Intel Arc GPU' };
    }
  }
  return fallbackArc ?? { supported: false, reason: 'no Intel Arc GPU found' };
}

function regCommand(env = process.env) {
  const root = env.SystemRoot || env.windir || 'C:\\Windows';
  const full = win32.join(root, 'System32', 'reg.exe');
  return existsSync(full) ? full : 'reg.exe';
}

function regQueryAsync(run, valueName, env = process.env) {
  return new Promise((resolve) => {
    try {
      run(
        regCommand(env),
        ['query', WIN_DISPLAY_CLASS_KEY, '/s', '/v', valueName],
        REG_OPTIONS,
        (error, stdout) => resolve(error ? '' : String(stdout || '')),
      );
    } catch {
      resolve('');
    }
  });
}

let intelXpuProbeCache;
let intelXpuProbePending;

/**
 * Non-blocking Intel Arc / XPU hardware probe: fills the cache that synchronous
 * `intelXpuCard` reads so startup never blocks the main thread. Never rejects.
 */
export function primeIntelXpuProbe({
  platform = process.platform,
  env = process.env,
  exists = existsSync,
  run = execFile,
  cache = true,
} = {}) {
  if (cache && intelXpuProbeCache) return Promise.resolve(intelXpuProbeCache);
  if (cache && intelXpuProbePending) return intelXpuProbePending;
  const pending = (async () => {
    if (!intelXpuDriverPresent(platform, exists, env)) {
      return { supported: false, reason: 'no Intel XPU driver present' };
    }
    if (platform === 'linux') return detectIntelXpuLinux();
    if (platform !== 'win32') return { supported: false, reason: 'unsupported platform' };
    const [matching, desc, mem] = await Promise.all([
      regQueryAsync(run, 'MatchingDeviceId', env),
      regQueryAsync(run, 'DriverDesc', env),
      regQueryAsync(run, 'HardwareInformation.qwMemorySize', env),
    ]);
    return parseIntelXpuWindowsRegistry(matching, desc, mem);
  })().then((result) => {
    if (cache) intelXpuProbeCache = result;
    return result;
  });
  if (cache) intelXpuProbePending = pending;
  return pending;
}

/** Test hook: forget the cached Intel XPU probe. */
export function resetIntelXpuProbe() {
  intelXpuProbeCache = undefined;
  intelXpuProbePending = undefined;
}

/** Reads the primed Intel XPU cache; probes synchronously only when unprimed. */
export function intelXpuCard({
  platform = process.platform,
  env = process.env,
  exists = existsSync,
  run = execFileSync,
  cache = true,
} = {}) {
  if (cache && intelXpuProbeCache) return intelXpuProbeCache;
  let result;
  if (!intelXpuDriverPresent(platform, exists, env)) {
    result = { supported: false, reason: 'no Intel XPU driver present' };
  } else if (platform === 'linux') {
    result = detectIntelXpuLinux();
  } else if (platform === 'win32') {
    const query = (valueName) => {
      try {
        return String(run(regCommand(env), ['query', WIN_DISPLAY_CLASS_KEY, '/s', '/v', valueName], REG_OPTIONS));
      } catch {
        return '';
      }
    };
    result = parseIntelXpuWindowsRegistry(
      query('MatchingDeviceId'),
      query('DriverDesc'),
      query('HardwareInformation.qwMemorySize'),
    );
  } else {
    result = { supported: false, reason: 'unsupported platform' };
  }
  if (cache) intelXpuProbeCache = result;
  return result;
}

/** Probe for a PyTorch-XPU-capable Intel Arc GPU before installing torch. */
export async function hasIntelXpuGpu({
  env = process.env,
  platform = process.platform,
  exists = existsSync,
  run = execFile,
} = {}) {
  const result = await primeIntelXpuProbe({ env, platform, exists, run, cache: false });
  return result.supported;
}

export function requestedTorchVariant(env = process.env) {
  const raw = (env.OMNIVOICE_TORCH_VARIANT || 'auto').trim().toLowerCase() || 'auto';
  const variant = raw === 'default' ? 'cuda' : raw;
  if (!['auto', 'cpu', 'cuda', 'rocm', 'xpu'].includes(variant)) {
    throw new Error('OMNIVOICE_TORCH_VARIANT must be auto, cpu, cuda, rocm, or xpu.');
  }
  return variant;
}

/** Explicit wheel choices win; Apple keeps its native MPS-capable distribution. */
export async function selectTorchVariant({
  env = process.env,
  platform = process.platform,
  arch = process.arch,
  nvidiaAvailable = () => hasNvidiaGpu({ env, platform }),
  intelXpuAvailable = () => hasIntelXpuGpu({ env, platform }),
} = {}) {
  const requested = requestedTorchVariant(env);
  if (requested === 'rocm' && platform === 'win32') {
    if (arch !== 'x64') throw new Error('Windows ROCm requires Windows x64 Python 3.12 (cp312).');
    return 'rocm';
  }
  if (platform === 'darwin') return 'native';
  if (requested === 'rocm' && platform === 'linux') return 'rocm';
  const xpuApplies = (platform === 'linux' || platform === 'win32') && arch === 'x64';
  if (requested === 'xpu') {
    if (!xpuApplies) throw new Error('Intel XPU PyTorch requires Linux or Windows x64.');
    return 'xpu';
  }
  const cpuWheelsApply =
    (platform === 'linux' && arch === 'x64') ||
    (platform === 'win32' && (arch === 'x64' || arch === 'arm64'));
  // Linux ARM keeps the lock's PyPI wheels, including explicit CPU requests.
  if (!cpuWheelsApply) return 'native';
  if (requested === 'cpu' || requested === 'cuda') return requested;
  if (platform === 'win32' && arch === 'arm64') return 'cpu';
  if ((env.OMNIVOICE_DEVICE || '').trim().toLowerCase() === 'cpu') return 'cpu';
  if (await nvidiaAvailable()) return 'cuda';
  if (xpuApplies && (await intelXpuAvailable())) return 'xpu';
  return 'cpu';
}

/** Both variants are frozen in uv.lock; never download CUDA before swapping to CPU or XPU. */
export function torchSyncArgs(variant) {
  return variant === 'cpu' || variant === 'xpu' ? ['--no-group', 'cuda', '--group', 'cpu'] : [];
}

/** The lock's CUDA runtime packages, excluding the hardware metadata binding. */
export function cudaOnlyPackages(lockText) {
  return [
    ...new Set(
      [...lockText.matchAll(/^name = "(nvidia-[a-z0-9-]+)"$/gm)]
        .map((match) => match[1])
        .filter((name) => name !== 'nvidia-ml-py'),
    ),
  ].sort();
}

/** Preserve SDK packages on repair; never lay locked CUDA/CT2 over the HIP overlay. */
export function windowsRocmSyncArgs(lockText) {
  return [
    '--inexact',
    ...['torch', 'torchaudio', 'torchvision', 'ctranslate2', ...cudaOnlyPackages(lockText)].flatMap(
      (name) => ['--no-install-package', name],
    ),
  ];
}
