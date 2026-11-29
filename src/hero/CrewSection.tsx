import { Tabs } from '@base-ui/react/tabs'
import NumberFlow from '@number-flow/react'
import { ArrowLeft, ArrowRight, ArrowUpRight, Heart, MapPin } from 'lucide-react'
import { AnimatePresence, m } from 'motion/react'
import { useEffect, useRef, useState } from 'react'
import { EARTH_CONNECT_WORDMARK } from './constellationData.ts'
import { CrewPortraitStage } from './CrewPortraitStage.tsx'
import { formatCoord, TEAM_MEMBERS, type TeamMember } from './editorialData.ts'
import { CoordFlow, EdTooltip } from './editorialUi.tsx'

const BIO_VARIANTS = {
  enter: (dir: number) => ({ opacity: 0, x: dir * 16 }),
  center: { opacity: 1, x: 0 },
  exit: (dir: number) => ({ opacity: 0, x: dir * -12 }),
}

function useCrewVisibility(scrollerRef: React.RefObject<HTMLElement | null>) {
  const [mounted, setMounted] = useState(false)
  const [visible, setVisible] = useState(false)

  const sectionRef = useRef<HTMLElement>(null)

  // Pre-mount Crew portraits & floating prop once idle (or immediately on scroll) so fast scrolling never pops in,
  // while IntersectionObserver keeps the WebGL2 animation loop paused until near the viewport.
  useEffect(() => {
    const scroller = scrollerRef.current
    const el = sectionRef.current
    const mountStage = () => setMounted(true)

    let cancelIdle: (() => void) | undefined
    if (scroller && scroller.scrollTop > 0) {
      mountStage()
    } else {
      const idleWin = window as Window & {
        requestIdleCallback?: (cb: () => void, opts?: { timeout?: number }) => number
        cancelIdleCallback?: (id: number) => void
      }
      if (idleWin.requestIdleCallback) {
        const id = idleWin.requestIdleCallback(mountStage, { timeout: 450 })
        cancelIdle = () => idleWin.cancelIdleCallback?.(id)
      } else {
        const id = window.setTimeout(mountStage, 250)
        cancelIdle = () => window.clearTimeout(id)
      }
    }

    let removeScroll: (() => void) | undefined
    if (scroller && scroller.scrollTop === 0) {
      const onScroll = () => {
        if (scroller.scrollTop > 0) {
          mountStage()
          scroller.removeEventListener('scroll', onScroll)
        }
      }
      scroller.addEventListener('scroll', onScroll, { passive: true })
      removeScroll = () => scroller.removeEventListener('scroll', onScroll)
    }

    if (!el || typeof IntersectionObserver === 'undefined') {
      setMounted(true)
      setVisible(true)
      return () => {
        cancelIdle?.()
        removeScroll?.()
      }
    }
    const io = new IntersectionObserver(
      entries => {
        for (const entry of entries) {
          if (entry.target === el) {
            if (entry.isIntersecting) mountStage()
            setVisible(entry.isIntersecting)
          }
        }
      },
      { root: scroller, rootMargin: '400px 0px 400px 0px', threshold: 0.01 },
    )
    io.observe(el)
    return () => {
      cancelIdle?.()
      removeScroll?.()
      io.disconnect()
    }
  }, [scrollerRef])

  return { sectionRef, mounted, visible }
}

function CrewNavigation({
  activeMember,
  selectCrew,
  stepCrew,
}: {
  activeMember: TeamMember
  selectCrew: (index: number) => void
  stepCrew: (delta: number) => void
}) {
  return (
    <div className="crew-top-bar">
      <h2 className="credits-heading">
        Made with <Heart className="credits-heart" aria-label="love" /> by
      </h2>

      <div className="crew-nav">
        <Tabs.Root
          value={activeMember.id}
          onValueChange={value => {
            const idx = TEAM_MEMBERS.findIndex(member => member.id === value)
            if (idx >= 0) selectCrew(idx)
          }}
        >
          <Tabs.List className="crew-name-strip" aria-label="Team members">
            {TEAM_MEMBERS.map(member => (
              <Tabs.Tab key={member.id} value={member.id} className="crew-name-btn">
                {member.name}
              </Tabs.Tab>
            ))}
            <Tabs.Indicator className="crew-tab-indicator" />
          </Tabs.List>
        </Tabs.Root>

        <div className="crew-arrows" aria-label="Carousel navigation">
          <button
            type="button"
            className="crew-arrow-btn"
            aria-label="Previous team member"
            onClick={() => stepCrew(-1)}
          >
            <ArrowLeft size={18} strokeWidth={1.75} aria-hidden="true" />
          </button>
          <button type="button" className="crew-arrow-btn" aria-label="Next team member" onClick={() => stepCrew(1)}>
            <ArrowRight size={18} strokeWidth={1.75} aria-hidden="true" />
          </button>
        </div>
      </div>
    </div>
  )
}

function CrewBio({
  activeMember,
  crewIndex,
  direction,
}: {
  activeMember: TeamMember
  crewIndex: number
  direction: 1 | -1
}) {
  return (
    <div className="crew-bio-col">
      <span className="crew-counter">
        <NumberFlow value={crewIndex + 1} format={{ minimumIntegerDigits: 2 }} /> /{' '}
        {String(TEAM_MEMBERS.length).padStart(2, '0')}
      </span>

      <AnimatePresence mode="wait" initial={false} custom={direction}>
        <m.div
          key={activeMember.id}
          className="crew-bio-body"
          custom={direction}
          variants={BIO_VARIANTS}
          initial="enter"
          animate="center"
          exit="exit"
          transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
        >
          <h3 className="crew-person-name">{activeMember.name}</h3>
          <p className="crew-person-role">{activeMember.role}</p>
          <p className="crew-person-bio">{activeMember.bio}</p>
        </m.div>
      </AnimatePresence>

      <p className="crew-person-coord" aria-label={`Born at ${formatCoord(activeMember.lat, activeMember.lon, 4)}`}>
        <EdTooltip label="Birthplace coordinates">
          <span className="crew-coord-trigger">
            <MapPin className="ed-icon" size={14} strokeWidth={1.75} aria-hidden="true" />
            <CoordFlow lat={activeMember.lat} lon={activeMember.lon} decimals={4} />
          </span>
        </EdTooltip>
      </p>

      <nav className="crew-socials" aria-label={`${activeMember.name} links`}>
        {activeMember.socials.map(social => (
          <a
            key={social.label}
            className="crew-social-link"
            href={social.href}
            target="_blank"
            rel="noopener noreferrer"
          >
            <span>{social.label}</span>
            <ArrowUpRight className="crew-social-arrow" size={14} strokeWidth={1.8} aria-hidden="true" />
          </a>
        ))}
      </nav>
    </div>
  )
}

export function CrewSection({ scrollerRef }: { scrollerRef: React.RefObject<HTMLElement | null> }) {
  const [crewIndex, setCrewIndex] = useState<number>(() => Math.floor(Math.random() * TEAM_MEMBERS.length))
  const [direction, setDirection] = useState<1 | -1>(1)
  const { sectionRef, mounted, visible } = useCrewVisibility(scrollerRef)
  const swipeStartRef = useRef<number | null>(null)

  const activeMember = TEAM_MEMBERS[crewIndex] ?? TEAM_MEMBERS[0]

  const selectCrew = (nextIdx: number) => {
    if (nextIdx === crewIndex) return
    setDirection(nextIdx > crewIndex ? 1 : -1)
    setCrewIndex(nextIdx)
  }

  const stepCrew = (delta: number) => {
    setDirection(delta >= 0 ? 1 : -1)
    setCrewIndex(prev => (prev + delta + TEAM_MEMBERS.length) % TEAM_MEMBERS.length)
  }

  return (
    <footer
      ref={sectionRef}
      className="credits-section ed-grid"
      aria-label="Team and data credits"
      onKeyDown={event => {
        if (event.key === 'ArrowLeft') stepCrew(-1)
        else if (event.key === 'ArrowRight') stepCrew(1)
      }}
    >
      <CrewNavigation activeMember={activeMember} selectCrew={selectCrew} stepCrew={stepCrew} />

      <div
        className="crew-carousel-stage"
        role="tabpanel"
        aria-label={activeMember.name}
        onTouchStart={event => {
          swipeStartRef.current = event.touches[0]?.clientX ?? null
        }}
        onTouchEnd={event => {
          const startX = swipeStartRef.current
          swipeStartRef.current = null
          const endX = event.changedTouches[0]?.clientX
          if (startX === null || endX === undefined) return
          const dx = endX - startX
          if (Math.abs(dx) > 42) stepCrew(dx < 0 ? 1 : -1)
        }}
      >
        <div className="crew-visual-col">
          {mounted && (
            <>
              <CrewPortraitStage members={TEAM_MEMBERS} activeIndex={crewIndex} visible={visible} />
              {TEAM_MEMBERS.map((member, idx) =>
                member.floatingProp ? (
                  <img
                    key={`${member.id}-prop`}
                    src={member.floatingProp.src}
                    alt={idx === crewIndex ? member.floatingProp.alt : ''}
                    aria-hidden={idx !== crewIndex}
                    decoding="async"
                    draggable={false}
                    className="crew-floating-prop"
                    data-active={idx === crewIndex ? 'true' : 'false'}
                  />
                ) : null,
              )}
            </>
          )}
        </div>

        <CrewBio activeMember={activeMember} crewIndex={crewIndex} direction={direction} />
      </div>

      <div className="credits-colophon">
        <p className="credits-mark">
          <span className="credits-mark-title" role="img" aria-label="Earth Connect">
            <span>{EARTH_CONNECT_WORDMARK[0]}</span> <span>{EARTH_CONNECT_WORDMARK[1]}</span>
          </span>
        </p>
        <p className="credits-origin">
          Created for NASA Space Apps Challenge 2026 · Special Mention · Open-source Apache-2.0
        </p>
        <p className="credits-sources">
          Terrain &amp; sky data from NASA MOLA / CTX, Lunar Reconnaissance Orbiter, GEBCO 2026, MODIS 4 km grid, NASA
          SVS Deep Star Map, and Earth Index.
        </p>
      </div>
    </footer>
  )
}
