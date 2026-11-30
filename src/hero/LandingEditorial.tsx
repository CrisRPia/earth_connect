import { Tooltip } from '@base-ui/react/tooltip'
import { domAnimation, LazyMotion, MotionConfig } from 'motion/react'
import type { EarthWorkspaceResources } from '../workspace/earthWorkspaceResources.ts'
import type { WorkspaceAssets } from '../workspace/workspaceAssets.ts'
import { AtlasSection } from './AtlasSection.tsx'
import { CopilotSection } from './CopilotSection.tsx'
import { CrewSection } from './CrewSection.tsx'

export function LandingEditorial({
  scrollerRef,
  assets,
  resources,
  onOpenWorkspace,
  onAtlasReady,
}: {
  scrollerRef: React.RefObject<HTMLElement | null>
  assets: WorkspaceAssets
  resources: EarthWorkspaceResources
  onOpenWorkspace: () => void
  onAtlasReady?: () => void
}) {
  return (
    <Tooltip.Provider delay={240} closeDelay={80}>
      <MotionConfig reducedMotion="user">
        <LazyMotion features={domAnimation} strict>
          <div className="editorial-root">
            {/* Opening · What Earth Connect is & why planetary-scale search matters */}
            <section className="intro-section ed-grid" aria-label="About Earth Connect">
              <div className="intro-topo" aria-hidden="true" />

              <h2 className="intro-headline">
                Find where Earth matches the <em className="intro-accent">Moon</em> and{' '}
                <em className="intro-accent">Mars.</em>
              </h2>

              <p className="intro-body">
                Crews and rovers train on terrestrial analogues—places on Earth with matching slopes, basins, and
                aridity. Compare any site on the Moon or Mars against 31.8 million Earth cells, live in your browser.
              </p>
            </section>

            <AtlasSection
              scrollerRef={scrollerRef}
              assets={assets}
              resources={resources}
              onOpenWorkspace={onOpenWorkspace}
              onReady={onAtlasReady}
            />
            <CopilotSection />
            <CrewSection scrollerRef={scrollerRef} />
          </div>
        </LazyMotion>
      </MotionConfig>
    </Tooltip.Provider>
  )
}
