import type { RefObject } from 'react'
import { BayerAnnotations } from './BayerAnnotations.tsx'

export function HeroTitle({
  stageRef,
  boundsRef,
}: {
  stageRef: RefObject<HTMLDivElement | null>
  boundsRef?: RefObject<HTMLElement | null>
}) {
  return (
    <div className="bridge-hero-copy">
      <div ref={stageRef} className="constellation-stage">
        {/* Invisible semantic heading overlaid on the WebGPU shader title for copy/paste & accessibility */}
        <h1 className="constellation-a11y-heading">
          <span className="constellation-a11y-row">Earth</span>{' '}
          <span className="constellation-a11y-row constellation-a11y-row-2">Connect</span>
        </h1>
        <BayerAnnotations
          stageRef={stageRef}
          boundsRef={boundsRef}
          svgClassName="constellation-bayer-svg"
          labelClassName="hero-bayer-label"
        />
      </div>
    </div>
  )
}
