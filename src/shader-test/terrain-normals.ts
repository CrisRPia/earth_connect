import { createAsyncDeviceCache, createDeviceCache, getCachedResource, joinWgsl, shaderModule } from './gpu.ts'
import fullscreenWgsl from './shaders/fullscreen.wgsl?raw'
import terrainCommonWgsl from './shaders/terrain-common.wgsl?raw'
import terrainNormalsWgsl from './shaders/terrain-normals.wgsl?raw'

const bakeNormalsShader = joinWgsl(fullscreenWgsl, terrainCommonWgsl, terrainNormalsWgsl)

type DeviceNormalCache = {
  textures: WeakMap<GPUTexture, Promise<GPUTexture>>
  created: GPUTexture[]
}

const getNormalCache = createDeviceCache<DeviceNormalCache>(device => {
  const created: GPUTexture[] = []
  void device.lost.then(() => {
    for (const texture of created) texture.destroy()
    created.length = 0
  })
  return { textures: new WeakMap(), created }
})

const getBakeNormalsPipeline = createAsyncDeviceCache(async device => {
  const module = await shaderModule(device, 'Bake terrain normals WGSL', bakeNormalsShader)
  const bindLayout = device.createBindGroupLayout({
    label: 'Bake terrain normals layout',
    entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } },
    ],
  })
  return device.createRenderPipelineAsync({
    label: 'Bake Earth terrain normal pyramid',
    layout: device.createPipelineLayout({ bindGroupLayouts: [bindLayout] }),
    vertex: { module, entryPoint: 'screenVertex' },
    fragment: { module, entryPoint: 'bakeNormals', targets: [{ format: 'rgba8unorm' }] },
  })
})

export function getSharedTerrainNormals(device: GPUDevice, terrain: GPUTexture): Promise<GPUTexture> {
  const cache = getNormalCache(device)
  return getCachedResource(cache.textures, terrain, async () => {
    const pipeline = await getBakeNormalsPipeline(device)
    const texture = device.createTexture({
      label: 'Baked Earth terrain normals and ridge AO',
      size: [terrain.width, terrain.height],
      mipLevelCount: terrain.mipLevelCount,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    })
    try {
      const encoder = device.createCommandEncoder({ label: 'Bake Earth terrain normal pyramid' })
      const fullView = terrain.createView()
      const layout = pipeline.getBindGroupLayout(0)
      for (let mip = 0; mip < terrain.mipLevelCount; mip++) {
        const group = device.createBindGroup({
          layout,
          entries: [
            { binding: 0, resource: terrain.createView({ baseMipLevel: mip, mipLevelCount: 1 }) },
            { binding: 1, resource: fullView },
          ],
        })
        const pass = encoder.beginRenderPass({
          label: `Bake terrain normals mip ${mip}`,
          colorAttachments: [
            {
              view: texture.createView({ baseMipLevel: mip, mipLevelCount: 1 }),
              loadOp: 'clear',
              storeOp: 'store',
            },
          ],
        })
        pass.setPipeline(pipeline)
        pass.setBindGroup(0, group)
        pass.draw(3)
        pass.end()
      }
      device.queue.submit([encoder.finish()])
      cache.created.push(texture)
      return texture
    } catch (error) {
      texture.destroy()
      throw error
    }
  })
}
