import { strict as assert } from 'node:assert'
import test from 'node:test'
import { ignoreRejection, runBestEffort, settleBestEffort } from '../src/bestEffort.ts'
import { CanvasTelemetry } from '../src/shader-test/surfaceTelemetry.ts'

function fixture(initial: DOMStringMap = {}) {
  const reads: string[] = []
  const writes: [string, string][] = []
  const deletions: string[] = []
  const dataset = new Proxy(initial, {
    get(target, key: string) {
      reads.push(key)
      return target[key]
    },
    set(target, key: string, value: string) {
      writes.push([key, value])
      target[key] = value
      return true
    },
    deleteProperty(target, key: string) {
      deletions.push(key)
      return Reflect.deleteProperty(target, key)
    },
  })
  const telemetry = new CanvasTelemetry({ dataset } as HTMLCanvasElement)
  return { dataset, telemetry, reads, writes, deletions }
}

test('telemetry writes only changed strings and serializes booleans', () => {
  const { telemetry, writes } = fixture({ ready: 'false' })
  telemetry.setBoolean('ready', false)
  telemetry.set('ready', 'true')
  telemetry.set('ready', 'true')
  telemetry.setBoolean('ready', true)
  assert.equal(telemetry.get('ready'), 'true')
  assert.deepEqual(writes, [['ready', 'true']])
})

test('increments seed from the dataset and respect external resets', () => {
  const { telemetry, dataset, writes } = fixture({ draws: '7' })
  assert.equal(telemetry.increment('draws'), 8)
  assert.equal(telemetry.increment('draws'), 9)
  assert.equal(telemetry.get('draws'), '9')
  assert.deepEqual(writes, [
    ['draws', '8'],
    ['draws', '9'],
  ])

  dataset.draws = '0'
  assert.equal(telemetry.increment('draws'), 1)

  telemetry.set('draws', '14')
  assert.equal(telemetry.increment('draws'), 15)
  telemetry.delete('draws')
  assert.equal(telemetry.increment('draws'), 1)
})

test('external deletions and edits are reflected on subsequent writes', () => {
  const { telemetry, dataset } = fixture()
  telemetry.setBoolean('ready', true)
  delete dataset.ready
  telemetry.setBoolean('ready', true)
  assert.equal(dataset.ready, 'true')
})

test('deletion handles preexisting and cached values without deleting an absent attribute', () => {
  const { telemetry, deletions } = fixture({ ready: '' })
  telemetry.delete('ready')
  telemetry.delete('ready')
  assert.equal(telemetry.get('ready'), undefined)
  telemetry.setBoolean('idle', false)
  telemetry.delete('idle')
  assert.equal(telemetry.get('idle'), undefined)
  assert.deepEqual(deletions, ['ready', 'idle'])
})

test('source reads reflect direct canvas updates and deletions', () => {
  const { telemetry, dataset, writes } = fixture()
  telemetry.set('source', 'computed')
  dataset.source = 'surface'
  assert.equal(telemetry.get('source'), 'surface')
  telemetry.set('source', 'computed')
  assert.equal(dataset.source, 'computed')
  telemetry.set('source', 'computed')
  assert.equal(writes.length, 3)
  delete dataset.source
  assert.equal(telemetry.get('source'), undefined)
})

test('ignoreRejection consumes native and thenable rejections and accepts absent promises', async () => {
  const rejection = new Error('optional operation failed')
  assert.equal(ignoreRejection(Promise.reject(rejection)), undefined)
  const thenable: PromiseLike<unknown> = {
    then(onFulfilled, onRejected) {
      return Promise.reject(rejection).then(onFulfilled, onRejected)
    },
  }
  assert.equal(ignoreRejection(thenable), undefined)
  assert.equal(ignoreRejection(undefined), undefined)
  assert.equal(ignoreRejection(null), undefined)
  await new Promise(resolve => setImmediate(resolve))
})

test('settleBestEffort preserves fulfilled values and returns undefined on rejection', async () => {
  assert.equal(await settleBestEffort(Promise.resolve(42)), 42)
  assert.equal(await settleBestEffort(Promise.reject(new Error('optional operation failed'))), undefined)
})

test('runBestEffort runs the callback and absorbs synchronous failures', () => {
  let calls = 0
  runBestEffort(() => {
    calls++
  })
  assert.doesNotThrow(() =>
    runBestEffort(() => {
      calls++
      throw new Error('optional operation failed')
    }),
  )
  assert.equal(calls, 2)
})
