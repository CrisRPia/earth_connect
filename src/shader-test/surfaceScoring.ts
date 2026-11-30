import { resolveScoreStyle, ScoreDistribution } from './score-style.ts'
import { type Selection } from './geometry.ts'
import { MISSING, SIZE } from './world-grid.ts'
import type { EarthScore } from '../earth-score/index.ts'
import {
  destroyScoreTextures,
  prepareComputedScores,
  readComputedScore,
  scoreTexturesMatch,
  type ScoreTextures,
} from './computed-scores.ts'
import type { SharedScoreLease } from './sharedScores.ts'
import type { ScoreDescription, ComputedSource, SavedScoreSlot } from './surfaceTypes.ts'
import type { SurfaceState } from './surfaceState.ts'

export class SurfaceScoring {
  private spareScoreMap: ScoreTextures | null = null
  private readonly scoreSlots = new Map<string, SavedScoreSlot>()
  private activeScoreSlot: string | null = null
  private activeScoreLease: (() => void) | null = null

  constructor(private readonly state: SurfaceState) {}

  get matchingScoreCount() {
    return this.state.distribution?.atLeast(this.state.options.minimumScore) ?? 0
  }

  get bestScoreLocation(): { latitude: number; longitude: number; score: number } | null {
    if (!this.state.computed || !this.state.distribution?.valid || this.state.computed.bestAddress === null) return null
    const center = this.state.computed.layout.locate(this.state.computed.bestAddress)?.center
    return center
      ? { latitude: center.latitude, longitude: center.longitude, score: this.state.distribution.best }
      : null
  }

  private isSlotOwned(textures: ScoreTextures | null): boolean {
    if (!textures) return false
    for (const slot of this.scoreSlots.values()) {
      if (slot.textures === textures) return true
    }
    return false
  }

  private disposePreviousScoreMap(
    previous: ScoreTextures | null,
    previousLease: (() => void) | null,
    recycleTarget?: { bankCount: number; sites: number },
  ) {
    if (previousLease) {
      previousLease()
      return
    }
    if (!previous || previous === this.state.scoreMap || this.isSlotOwned(previous)) return
    if (recycleTarget) this.recycleScoreMap(previous, recycleTarget.bankCount, recycleTarget.sites)
    else destroyScoreTextures(previous)
  }

  private disposeReplacedSlot(previous: SavedScoreSlot | undefined, nextTextures: ScoreTextures) {
    if (!previous) return
    if (previous.release) {
      previous.release()
    } else if (previous.textures !== nextTextures && previous.textures !== this.state.scoreMap) {
      destroyScoreTextures(previous.textures)
    }
  }

  private slotBestLocation(computed: ComputedSource, distribution: ScoreDistribution) {
    if (!distribution.valid || computed.bestAddress === null) return null
    const center = computed.layout.locate(computed.bestAddress)?.center
    return center ? { latitude: center.latitude, longitude: center.longitude, score: distribution.best } : null
  }

  /** Retain a device-shared computed score lease under a named slot without copying or recomputing. */
  cacheSharedComputedScores(
    slot: string,
    lease: SharedScoreLease,
    { name, description }: ScoreDescription,
  ): { latitude: number; longitude: number; score: number } | null {
    if (this.state.resources.computeDevice !== lease.device) {
      lease.release()
      throw new Error('The WebGPU device changed while preparing scores.')
    }
    const previous = this.scoreSlots.get(slot)
    const entry: SavedScoreSlot = {
      ...lease.data,
      score: { name, description },
      release: lease.release,
    }
    this.scoreSlots.set(slot, entry)
    if (this.activeScoreSlot === slot) {
      this.refreshActiveScoreSlot(entry, previous)
    } else {
      this.disposeReplacedSlot(previous, entry.textures)
    }
    return this.slotBestLocation(entry.computed, entry.distribution)
  }

  /** Publish a device-shared computed score lease directly without copying or recomputing. */
  setSharedComputedScores(lease: SharedScoreLease, { name, description }: ScoreDescription) {
    this.state.pendingComputed?.abort()
    if (this.state.resources.computeDevice !== lease.device) {
      lease.release()
      throw new Error('The WebGPU device changed while preparing scores.')
    }
    const previous = this.state.scoreMap
    const previousLease = this.activeScoreLease
    this.state.scoreMap = lease.data.textures
    this.state.computed = lease.data.computed
    this.activeScoreSlot = null
    this.activeScoreLease = lease.release
    this.state.resources.bindResources()
    this.disposePreviousScoreMap(previous, previousLease)
    this.publishScoreInfo({ name, description }, lease.data.distribution, lease.data.entries, lease.data.bytes)
    this.state.frameLoop.invalidate()
  }

  /**
   * Prepare and retain a computed score texture set under a named slot without
   * interrupting the currently displayed score map (unless that slot is active).
   */
  async cacheComputedScores(
    slot: string,
    earth: EarthScore,
    { name, description }: ScoreDescription,
    signal?: AbortSignal,
  ): Promise<{ latitude: number; longitude: number; score: number } | null> {
    signal?.throwIfAborted()
    const device = this.state.resources.computeDevice
    const map = this.state.scoreMap
    if (!device || !map) throw new Error('WebGPU is still initializing. Try again shortly.')
    const bankCount = map.banks.length
    const sites = earth.layout.sites.length
    const existingTextures = this.reusableSlotTextures(slot, bankCount, sites)
    const { textures, histogram, bestAddress, bytes } = await prepareComputedScores(
      device,
      earth,
      this.state.bankSize,
      bankCount,
      signal,
      existingTextures,
    )
    if (signal?.aborted || this.state.resources.computeDevice !== device) {
      if (!existingTextures) destroyScoreTextures(textures)
      signal?.throwIfAborted()
      throw new Error('The WebGPU device changed while preparing scores.')
    }
    const previous = this.scoreSlots.get(slot)
    const distribution = new ScoreDistribution(histogram)
    const entry: SavedScoreSlot = {
      textures,
      computed: { layout: earth.layout, bestAddress },
      distribution,
      score: { name, description },
      entries: earth.layout.rows,
      bytes,
    }
    this.scoreSlots.set(slot, entry)
    if (this.activeScoreSlot === slot) this.refreshActiveScoreSlot(entry, previous)
    else this.disposeReplacedSlot(previous, entry.textures)
    return this.slotBestLocation(entry.computed, distribution)
  }

  private reusableSlotTextures(slot: string, bankCount: number, sites: number) {
    const existing = this.scoreSlots.get(slot)
    if (existing?.release) return undefined
    const textures = existing?.textures
    if (
      textures &&
      textures !== this.state.scoreMap &&
      scoreTexturesMatch(textures, this.state.bankSize, bankCount, sites)
    )
      return textures
  }

  private refreshActiveScoreSlot(entry: SavedScoreSlot, replaced?: SavedScoreSlot) {
    const oldMap = this.state.scoreMap
    const oldLease = this.activeScoreLease
    this.state.scoreMap = entry.textures
    this.state.computed = entry.computed
    this.activeScoreLease = null
    this.state.resources.bindResources()
    if (replaced && replaced.textures === oldMap) {
      if (replaced.release) replaced.release()
      else if (replaced.textures !== entry.textures && !this.isSlotOwned(replaced.textures)) {
        destroyScoreTextures(replaced.textures)
      }
    } else {
      this.disposePreviousScoreMap(oldMap, oldLease)
      if (replaced) this.disposeReplacedSlot(replaced, entry.textures)
    }
    this.publishScoreInfo(entry.score, entry.distribution, entry.entries, entry.bytes)
    this.state.frameLoop.invalidate()
  }

  /** Instant O(1) swap to a previously cached score slot (no GPU recompute). */
  activateScoreSlot(slot: string): boolean {
    if (this.activeScoreSlot === slot) return true
    const entry = this.scoreSlots.get(slot)
    if (!entry) return false
    const previous = this.state.scoreMap
    const previousLease = this.activeScoreLease
    this.state.scoreMap = entry.textures
    this.state.computed = entry.computed
    this.activeScoreSlot = slot
    this.activeScoreLease = null
    this.state.resources.bindResources()
    this.disposePreviousScoreMap(previous, previousLease, {
      bankCount: entry.textures.banks.length,
      sites: entry.computed.layout.sites.length,
    })
    this.publishScoreInfo(entry.score, entry.distribution, entry.entries, entry.bytes)
    this.state.frameLoop.invalidate()
    return true
  }

  /**
   * Publish previously dispatched scores from this device. The caller owns
   * EarthScore and serializes dispatches that share its output buffers.
   */
  async setComputedScores(earth: EarthScore, { name, description }: ScoreDescription, signal?: AbortSignal) {
    signal?.throwIfAborted()
    const device = this.state.resources.computeDevice
    const map = this.state.scoreMap
    if (!device || !map) throw new Error('WebGPU is still initializing. Try again shortly.')
    this.state.pendingComputed?.abort()
    const request = new AbortController()
    this.state.pendingComputed = request
    const active = signal ? AbortSignal.any([signal, request.signal]) : request.signal
    const started = performance.now()
    const bankCount = map.banks.length
    const sites = earth.layout.sites.length
    let target = this.takeSpareScoreMap(bankCount, sites)
    try {
      const { textures, histogram, bestAddress, bytes } = await prepareComputedScores(
        device,
        earth,
        this.state.bankSize,
        bankCount,
        active,
        target ?? undefined,
      )
      target = null
      if (active.aborted || this.state.resources.computeDevice !== device) {
        if (this.state.resources.computeDevice === device) this.recycleScoreMap(textures, bankCount, sites)
        else destroyScoreTextures(textures)
        active.throwIfAborted()
        throw new Error('The WebGPU device changed while preparing scores.')
      }
      const previous = this.state.scoreMap
      const previousLease = this.activeScoreLease
      this.state.scoreMap = textures
      this.state.computed = { layout: earth.layout, bestAddress }
      this.activeScoreSlot = null
      this.activeScoreLease = null
      this.state.resources.bindResources()
      this.disposePreviousScoreMap(previous, previousLease, { bankCount, sites })
      const entries = earth.layout.rows
      const distribution = new ScoreDistribution(histogram)
      this.publishScoreInfo({ name, description }, distribution, entries, bytes)
      this.state.frameLoop.invalidate()
      this.state.onStatus(
        `Live query · ${name}\n${description}\n4 × 4 km · ${distribution.valid.toLocaleString()} valid cells\n${earth.layout.sites.length} × ${SIZE}² tiles · ${(bytes / 2 ** 20).toFixed(1)} MiB GPU incl. LODs\nPrepared in ${((performance.now() - started) / 1000).toFixed(1)} s (WebGPU)`,
      )
    } catch (error) {
      if (target) {
        if (this.state.resources.computeDevice === device && !this.spareScoreMap) this.spareScoreMap = target
        else destroyScoreTextures(target)
      }
      throw error
    } finally {
      if (this.state.pendingComputed === request) this.state.pendingComputed = null
    }
  }

  private takeSpareScoreMap(bankCount: number, sites: number) {
    const target = this.spareScoreMap
    this.spareScoreMap = null
    if (!target || scoreTexturesMatch(target, this.state.bankSize, bankCount, sites)) return target
    destroyScoreTextures(target)
    return null
  }

  private recycleScoreMap(textures: ScoreTextures, bankCount: number, sites: number) {
    if (!this.spareScoreMap && scoreTexturesMatch(textures, this.state.bankSize, bankCount, sites)) {
      this.spareScoreMap = textures
    } else {
      destroyScoreTextures(textures)
    }
  }

  private publishScoreInfo(score: ScoreDescription, distribution: ScoreDistribution, entries: number, bytes: number) {
    this.state.scoreRevision++
    this.state.heroBackdrop = null
    this.state.distribution = distribution
    this.state.style = resolveScoreStyle(distribution, this.state.options, this.state.style)
    this.state.selected = null
    this.state.loupe.syncPeakLoupeTarget()
    const { telemetry } = this.state
    telemetry.set('source', 'computed')
    telemetry.set('cells', String(distribution.valid))
    telemetry.set('entries', String(entries))
    telemetry.set('scoreBytes', String(entries * 2))
    telemetry.set('gpuScoreBytes', String(bytes))
    telemetry.set('bestScore', String(distribution.best))
    telemetry.set('scoreName', score.name)
    telemetry.set('scoreDescription', score.description)
    this.state.onPick(null, null)
  }

  clearComputedScores() {
    this.state.computed = null
    this.state.distribution = null
    this.state.peakLoupeState = null
    this.state.style = resolveScoreStyle(null, this.state.options, this.state.style)
    this.state.selected = null
    for (const key of [
      'source',
      'cells',
      'entries',
      'scoreBytes',
      'gpuScoreBytes',
      'bestScore',
      'scoreName',
      'scoreDescription',
    ] as const)
      this.state.telemetry.delete(key)
    this.state.onPick(null, null)
    this.state.onStatus('Recovering WebGPU…')
  }

  focusBest() {
    if (
      !this.state.distribution?.valid ||
      this.state.distribution.best < this.state.options.minimumScore ||
      !this.state.computed
    )
      return
    const { bestAddress, layout } = this.state.computed
    const center = bestAddress === null ? null : layout.locate(bestAddress)?.center
    if (center)
      this.state.view.focusScore(
        (center.longitude * Math.PI) / 180,
        (center.latitude * Math.PI) / 180,
        this.state.distribution.best,
      )
  }

  reportPickedScore(selection: Selection | null) {
    if (!selection || !this.state.computed) this.state.onPick(selection, null)
    else void this.reportComputedPick(selection, this.state.computed)
  }

  private async reportComputedPick(selection: Selection, source: ComputedSource) {
    const device = this.state.resources.computeDevice
    const map = this.state.scoreMap
    if (!device || !map) return
    const address = source.layout.addressAt(selection.longitude, selection.latitude)
    const current = () =>
      this.state.selected === selection &&
      this.state.computed === source &&
      this.state.resources.computeDevice === device
    try {
      const code = address
        ? await readComputedScore(
            device,
            map,
            this.state.bankSize,
            Math.floor(address.address / SIZE ** 2),
            address.x,
            address.y,
          )
        : MISSING
      if (current()) this.state.onPick(selection, code === MISSING ? null : code / 65534)
    } catch (error) {
      if (current()) this.state.onError(error instanceof Error ? error : new Error(String(error)))
    }
  }

  releaseScoreMaps() {
    const borrowed = new Set<ScoreTextures>()
    if (this.activeScoreLease) {
      if (this.state.scoreMap) borrowed.add(this.state.scoreMap)
      this.activeScoreLease()
      this.activeScoreLease = null
    }
    for (const slot of this.scoreSlots.values()) {
      if (slot.release) {
        borrowed.add(slot.textures)
        slot.release()
      }
    }
    const uniqueScoreMaps = new Set<ScoreTextures>()
    if (this.state.scoreMap && !borrowed.has(this.state.scoreMap)) uniqueScoreMaps.add(this.state.scoreMap)
    if (this.spareScoreMap && !borrowed.has(this.spareScoreMap)) uniqueScoreMaps.add(this.spareScoreMap)
    for (const slot of this.scoreSlots.values()) {
      if (!slot.release && !borrowed.has(slot.textures)) uniqueScoreMaps.add(slot.textures)
    }
    for (const map of uniqueScoreMaps) destroyScoreTextures(map)
    this.scoreSlots.clear()
    this.activeScoreSlot = null
    this.state.scoreMap = null
    this.spareScoreMap = null
  }
}
