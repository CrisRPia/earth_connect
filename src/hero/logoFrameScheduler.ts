export function createLogoFrameScheduler(
  render: (reducedMotion: boolean) => boolean,
  reducedMotion: () => boolean,
  onReady: () => void,
) {
  let frameId = 0
  let readyId = 0
  let announced = false
  let disposed = false

  const schedule = () => {
    if (!disposed && !frameId) frameId = requestAnimationFrame(frame)
  }

  function frame() {
    frameId = 0
    if (disposed) return
    if (render(reducedMotion()) && !announced) {
      announced = true
      readyId = requestAnimationFrame(() => {
        readyId = 0
        if (!disposed) onReady()
      })
    }
    if (!reducedMotion()) schedule()
  }

  return {
    schedule,
    motionChanged() {
      if (reducedMotion() && frameId) {
        cancelAnimationFrame(frameId)
        frameId = 0
      }
      schedule()
    },
    destroy() {
      disposed = true
      cancelAnimationFrame(frameId)
      cancelAnimationFrame(readyId)
    },
  }
}
