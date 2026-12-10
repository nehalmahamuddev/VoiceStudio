// @vitest-environment node
import { mkdtemp, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  intelXpuDriverPresent,
  parseIntelXpuWindowsRegistry,
  detectIntelXpuLinux,
  selectTorchVariant,
} from '../../scripts/torch-variant.mjs';
import {
  CPU_TORCH_ARGS,
  CPU_TORCH_PINS,
  LEGACY_CUDA_FALLBACK_MARKER,
  XPU_TORCH_ARGS,
  XPU_TORCH_INDEX,
  XPU_TORCH_PINS,
  XPU_TORCH_PROBE_PREFIX,
  installRuntime,
  parseXpuTorchProbe,
  resolveTorchVariant,
  runtimePython,
} from './runtime-project';
import { detectSetupHardware } from './setup-hardware';

const hoisted = vi.hoisted(() => ({
  intelXpu: { supported: true, gpu: 'Intel(R) Arc(TM) A750 Graphics', reason: 'discrete Intel GPU (8 GB)' },
}));

vi.mock('./runtime-download', () => ({ downloadRuntimeInstaller: vi.fn() }));
vi.mock('node:fs/promises', async (importOriginal) => ({
  ...(await importOriginal<typeof import('node:fs/promises')>()),
  statfs: vi.fn(async () => ({ bavail: 100 * 1024 ** 3, bsize: 1 })),
}));
vi.mock('../../scripts/torch-variant.mjs', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../scripts/torch-variant.mjs')>()),
  nvidiaDriverPresent: () => false,
  intelXpuDriverPresent: () => true,
  intelXpuCard: () => hoisted.intelXpu,
}));

const A750_MATCHING = `
HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0000
    MatchingDeviceId    REG_SZ    PCI\\VEN_8086&DEV_56A1&SUBSYS_15731EF7

HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0001
    MatchingDeviceId    REG_SZ    Root\\MuMuPlayerIddDriver
`;
const A750_DESC = `
HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0000
    DriverDesc    REG_SZ    Intel(R) Arc(TM) A750 Graphics

HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0001
    DriverDesc    REG_SZ    MuMuPlayer Virtual Display Adapter
`;
const A750_MEM = `
HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0000
    HardwareInformation.qwMemorySize    REG_QWORD    0x200000000
`;

const UHD_MATCHING = `
HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0000
    MatchingDeviceId    REG_SZ    PCI\\VEN_8086&DEV_4680
`;
const UHD_DESC = `
HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0000
    DriverDesc    REG_SZ    Intel(R) UHD Graphics 770
`;
const UHD_MEM = `
HKEY_LOCAL_MACHINE\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\0000
    HardwareInformation.qwMemorySize    REG_QWORD    0x8000000
`;

describe('Intel Arc / XPU detection', () => {
  it('recognizes Intel Arc A750 from Windows display registry', () => {
    const res = parseIntelXpuWindowsRegistry(A750_MATCHING, A750_DESC, A750_MEM);
    expect(res.supported).toBe(true);
    expect(res.gpu).toBe('Intel(R) Arc(TM) A750 Graphics');
  });

  it('ignores plain Intel UHD integrated graphics', () => {
    const res = parseIntelXpuWindowsRegistry(UHD_MATCHING, UHD_DESC, UHD_MEM);
    expect(res.supported).toBe(false);
  });

  it('detects discrete Intel Arc on Linux DRM sysfs and skips 00:02.0 iGPU', () => {
    const res = detectIntelXpuLinux('/sys/class/drm', {
      readdir: () => ['card0', 'card1'],
      readFile: (p: string) => {
        if (p.endsWith('vendor')) return '0x8086\n';
        if (p.includes('card1') && p.endsWith('product_name')) return 'Intel Arc A750\n';
        return '';
      },
      realpath: (p: string) => (p.includes('card0') ? '/sys/devices/pci0000:00/0000:00:02.0' : '/sys/devices/pci0000:00/0000:03:00.0'),
    });
    expect(res.supported).toBe(true);
    expect(res.gpu).toBe('Intel Arc A750');
  });

  it('gates Windows on ze_loader.dll and Linux on DRM render node', async () => {
    const actual = await vi.importActual<typeof import('../../scripts/torch-variant.mjs')>(
      '../../scripts/torch-variant.mjs',
    );
    expect(
      actual.intelXpuDriverPresent('win32', (p: string) => p.endsWith('ze_loader.dll'), {
        SystemRoot: 'C:\\Windows',
      }),
    ).toBe(true);
    expect(actual.intelXpuDriverPresent('win32', () => false, { SystemRoot: 'C:\\Windows' })).toBe(false);
    expect(actual.intelXpuDriverPresent('linux', (p: string) => p === '/dev/dri/renderD128')).toBe(true);
    expect(actual.intelXpuDriverPresent('darwin', () => true)).toBe(false);
    expect(intelXpuDriverPresent).toBeDefined();
  });
});

describe('resolveTorchVariant & selectTorchVariant for Intel XPU', () => {
  const noNvidia = () => false;
  const hasNvidia = () => true;
  const hasArc = () => true;
  const noArc = () => false;

  it('auto-selects xpu on Windows/Linux x64 when Intel Arc is present and no NVIDIA driver', () => {
    for (const platform of ['win32', 'linux'] as const) {
      expect(resolveTorchVariant({}, platform, 'x64', noNvidia, () => false, hasArc)).toEqual({
        variant: 'xpu',
        explicit: false,
      });
    }
  });

  it('prefers NVIDIA CUDA when both NVIDIA and Intel GPUs exist', () => {
    expect(resolveTorchVariant({}, 'win32', 'x64', hasNvidia, () => false, hasArc).variant).toBe('default');
  });

  it('honors explicit xpu and cpu overrides', () => {
    expect(
      resolveTorchVariant({ OMNIVOICE_TORCH_VARIANT: 'xpu' }, 'win32', 'x64', noNvidia, () => false, noArc),
    ).toEqual({ variant: 'xpu', explicit: true });
    expect(
      resolveTorchVariant({ OMNIVOICE_TORCH_VARIANT: 'cpu' }, 'win32', 'x64', noNvidia, () => false, hasArc),
    ).toEqual({ variant: 'cpu', explicit: true });
  });

  it('selectTorchVariant picks xpu for source setup on Arc hosts', async () => {
    expect(
      await selectTorchVariant({
        env: {},
        platform: 'win32',
        arch: 'x64',
        nvidiaAvailable: async () => false,
        intelXpuAvailable: async () => true,
      }),
    ).toBe('xpu');
  });

  it('detectSetupHardware reports Intel Arc with xpu build', async () => {
    expect(
      await detectSetupHardware({
        platform: 'win32',
        arch: 'x64',
        env: {},
        hasNvidia: () => false,
        hasIntelXpu: () => true,
        intelGpuName: () => 'Intel(R) Arc(TM) A750 Graphics',
      }),
    ).toEqual({ gpu: 'Intel(R) Arc(TM) A750 Graphics', build: 'xpu' });
  });
});

describe('XPU runtime install & fallback', () => {
  const roots: string[] = [];
  const LOCK = 'version = 1\n[[package]]\nname = "torch"\nversion = "2.10.0"\n';

  async function fixture() {
    const root = await mkdtemp(join(tmpdir(), 'vs-xpu-'));
    roots.push(root);
    const bundle = join(root, 'bundle');
    const project = join(root, 'runtime');
    for (const dir of ['backend', 'config', 'omnivoice', 'scripts', 'vendor/wheels']) {
      await mkdir(join(bundle, dir), { recursive: true });
    }
    for (const file of [
      'pyproject.toml',
      'README.md',
      'LICENSE',
      'backend/main.py',
      'config/app.json',
      'omnivoice/__init__.py',
      'scripts/windows-rocm-recipe.json',
      'scripts/smoke_windows_rocm.py',
      'vendor/wheels/docopt-0.6.2-py2.py3-none-any.whl',
    ]) {
      await writeFile(join(bundle, file), file);
    }
    await writeFile(join(bundle, 'uv.lock'), LOCK);
    return { bundle, project };
  }

  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn(async () => ({ ok: true })));
    vi.stubEnv('OMNIVOICE_TORCH_VARIANT', '');
    vi.spyOn(process, 'platform', 'get').mockReturnValue('win32');
    vi.spyOn(process, 'arch', 'get').mockReturnValue('x64');
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    vi.unstubAllEnvs();
    await Promise.all(roots.splice(0).map((r) => rm(r, { recursive: true, force: true })));
  });

  it('installs XPU pins and passes probe on healthy Arc driver', async () => {
    const { bundle, project } = await fixture();
    const run = vi.fn(async (_cmd: string, args: string[]) => {
      await mkdir(dirname(runtimePython(project)), { recursive: true });
      await writeFile(runtimePython(project), 'python');
      await writeFile(join(project, '.venv', 'pyvenv.cfg'), 'home = managed');
      if (args[0] === '-c' && args[1]?.includes(XPU_TORCH_PROBE_PREFIX)) {
        return `${XPU_TORCH_PROBE_PREFIX}{"ok":true,"reason":""}\n`;
      }
      return '';
    });

    await installRuntime(bundle, project, 'uv', run, new AbortController().signal);

    const pipCalls = run.mock.calls.filter(([, args]) => args[0] === 'pip' && args[1] === 'install');
    expect(pipCalls).toHaveLength(1);
    expect(pipCalls[0]![1]).toEqual(expect.arrayContaining([...XPU_TORCH_PINS, ...XPU_TORCH_ARGS]));
    expect(XPU_TORCH_INDEX).toBe('https://download.pytorch.org/whl/xpu');
    expect(parseXpuTorchProbe(`${XPU_TORCH_PROBE_PREFIX}{"ok":true,"reason":""}`)).toEqual({
      ok: true,
      reason: '',
    });
  });

  it('falls back to CPU wheels when auto-selected XPU fails its probe', async () => {
    const { bundle, project } = await fixture();
    const run = vi.fn(async (_cmd: string, args: string[]) => {
      await mkdir(dirname(runtimePython(project)), { recursive: true });
      await writeFile(runtimePython(project), 'python');
      await writeFile(join(project, '.venv', 'pyvenv.cfg'), 'home = managed');
      if (args[0] === '-c' && args[1]?.includes(XPU_TORCH_PROBE_PREFIX)) {
        return `${XPU_TORCH_PROBE_PREFIX}{"ok":false,"reason":"driver too old"}\n`;
      }
      return '';
    });

    await installRuntime(bundle, project, 'uv', run, new AbortController().signal);

    const pipCalls = run.mock.calls.filter(([, args]) => args[0] === 'pip' && args[1] === 'install');
    expect(pipCalls).toHaveLength(2);
    expect(pipCalls[1]![1]).toEqual(expect.arrayContaining([...CPU_TORCH_PINS, ...CPU_TORCH_ARGS]));
    expect(await readFile(join(project, LEGACY_CUDA_FALLBACK_MARKER), 'utf8')).toContain('driver too old');
  });
});
