import { installGpuPassProfiler } from './gpuPassProfiler.ts'

export const WEBGPU_UNAVAILABLE_MESSAGE =
  'Earth Connect requires WebGPU. Open this page in Chrome, Edge, or Safari 26+, or enable dom.webgpu.enabled in Firefox (about:config; Firefox WebGPU may experience performance issues).'

type SurfaceDevice = { device: GPUDevice; adapter: GPUAdapter }
type DeviceEntry = { ready: Promise<SurfaceDevice>; users: number; lost: Set<(info: GPUDeviceLostInfo) => void> }

async function createSurfaceDevice(): Promise<SurfaceDevice> {
  if (!navigator.gpu) throw new Error(WEBGPU_UNAVAILABLE_MESSAGE)
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
    (await navigator.gpu.requestAdapter())
  if (!adapter) {
    throw new Error(
      'WebGPU is enabled, but no compatible GPU adapter was found. Make sure hardware acceleration is turned on in your browser settings.',
    )
  }
  const baseFeatures = (['float32-filterable', 'texture-compression-bc'] as const).filter(feature =>
    adapter.features.has(feature),
  )
  const requiredFeatures: GPUFeatureName[] = adapter.features.has('timestamp-query')
    ? [...baseFeatures, 'timestamp-query']
    : [...baseFeatures]
  const requiredLimits: Record<string, number> =
    adapter.limits.maxTextureArrayLayers >= 512 ? { maxTextureArrayLayers: 512 } : {}
  const attempts: GPUDeviceDescriptor[] = [
    { requiredFeatures, requiredLimits },
    ...(Object.keys(requiredLimits).length ? [{ requiredFeatures }] : []),
    ...(baseFeatures.length && requiredFeatures.length > baseFeatures.length
      ? [{ requiredFeatures: baseFeatures, requiredLimits }, { requiredFeatures: baseFeatures }]
      : []),
    {},
  ]
  let device: GPUDevice | undefined
  let lastError: unknown
  for (const descriptor of attempts) {
    try {
      device = await adapter.requestDevice(descriptor)
      break
    } catch (error) {
      lastError = error
    }
  }
  if (!device) throw lastError
  installGpuPassProfiler(device)
  return { adapter, device }
}

export function createSurfaceDevicePool() {
  let current: DeviceEntry | undefined

  return function acquireDevice() {
    if (!current) {
      const entry: DeviceEntry = { ready: createSurfaceDevice(), users: 0, lost: new Set() }
      current = entry
      const retire = () => {
        if (current === entry) current = undefined
      }
      void entry.ready.then(
        ({ device }) =>
          device.lost.then(info => {
            retire()
            for (const listener of entry.lost) listener(info)
          }),
        retire,
      )
    }
    const entry = current
    entry.users++
    let listener: ((info: GPUDeviceLostInfo) => void) | undefined
    let released = false
    return {
      ready: entry.ready,
      onLost(callback: (info: GPUDeviceLostInfo) => void) {
        if (released) return
        if (listener) entry.lost.delete(listener)
        listener = callback
        entry.lost.add(callback)
      },
      release() {
        if (released) return
        released = true
        if (listener) entry.lost.delete(listener)
        if (--entry.users) return
        if (current === entry) current = undefined
        void entry.ready.then(
          ({ device }) => device.destroy(),
          () => {},
        )
      },
    }
  }
}
