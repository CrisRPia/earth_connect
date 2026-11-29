import { createDeviceCache, uploadBuffer } from './gpu.ts'
import { createPatchMesh } from './quadtreePatchMesh.ts'

const mesh = createPatchMesh()

export const getSharedPatchMesh = createDeviceCache(device => {
  const vertexBuffer = uploadBuffer(device, 'Quadtree patch vertices', mesh.vertices, GPUBufferUsage.VERTEX)
  let indexBuffer: GPUBuffer
  try {
    indexBuffer = uploadBuffer(device, 'Quadtree patch indices', mesh.indices, GPUBufferUsage.INDEX)
  } catch (error) {
    vertexBuffer.destroy()
    throw error
  }
  void device.lost.then(() => {
    vertexBuffer.destroy()
    indexBuffer.destroy()
  })
  return { vertexBuffer, indexBuffer, indexCount: mesh.indexCount }
})
