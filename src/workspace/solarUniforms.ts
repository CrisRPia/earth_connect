export function writeFloat4(out: Float32Array, offset: number, x: number, y: number, z: number, w: number) {
  out[offset] = x
  out[offset + 1] = y
  out[offset + 2] = z
  out[offset + 3] = w
}

export function createUniformBuffer(device: GPUDevice, label: string, size: number) {
  return device.createBuffer({ label, size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.UNIFORM })
}

export function bindSceneBuffers(device: GPUDevice, layout: GPUBindGroupLayout, view: GPUBuffer, data: GPUBuffer) {
  return device.createBindGroup({
    layout,
    entries: [
      { binding: 0, resource: { buffer: view } },
      { binding: 1, resource: { buffer: data } },
    ],
  })
}
