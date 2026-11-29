import { useEffect, useRef, useState } from 'react'
import { CrewPortraitStage } from './CrewPortraitStage.tsx'
import { formatCoord, TEAM_MEMBERS } from './editorialData.ts'

export function CrewSection({ scrollerRef }: { scrollerRef: React.RefObject<HTMLElement | null> }) {
  const [crewIndex, setCrewIndex] = useState<number>(() => Math.floor(Math.random() * TEAM_MEMBERS.length))
  const [mounted, setMounted] = useState(false)
  const [visible, setVisible] = useState(false)

  const sectionRef = useRef<HTMLElement>(null)
  const swipeStartRef = useRef<number | null>(null)

  const activeMember = TEAM_MEMBERS[crewIndex] ?? TEAM_MEMBERS[0]

  // Mount lazily as the Crew section nears the viewport and pause rAF cleanly when offscreen.
  useEffect(() => {
    const el = sectionRef.current
    if (!el || typeof IntersectionObserver === 'undefined') {
      setMounted(true)
      setVisible(true)
      return
    }
    const io = new IntersectionObserver(
      entries => {
        for (const entry of entries) {
          if (entry.target === el) {
            if (entry.isIntersecting) setMounted(true)
            setVisible(entry.isIntersecting)
          }
        }
      },
      { root: scrollerRef.current, rootMargin: '280px 0px 280px 0px', threshold: 0.01 },
    )
    io.observe(el)
    return () => io.disconnect()
  }, [scrollerRef])

  const stepCrew = (delta: number) => {
    setCrewIndex(prev => (prev + delta + TEAM_MEMBERS.length) % TEAM_MEMBERS.length)
  }

  return (
    <footer
      ref={sectionRef}
      className="credits-section"
      aria-label="Team and data credits"
      onKeyDown={event => {
        if (event.key === 'ArrowLeft') stepCrew(-1)
        else if (event.key === 'ArrowRight') stepCrew(1)
      }}
    >
      <div className="crew-top-bar">
        <h2 className="credits-heading">Made by</h2>

        <div className="crew-name-strip" role="tablist" aria-label="Team members">
          {TEAM_MEMBERS.map((member, idx) => {
            const selected = idx === crewIndex
            return (
              <button
                key={member.id}
                type="button"
                role="tab"
                aria-selected={selected}
                className="crew-name-btn"
                onClick={() => setCrewIndex(idx)}
              >
                {member.name}
              </button>
            )
          })}
        </div>

        <div className="crew-arrows" aria-label="Carousel navigation">
          <button
            type="button"
            className="crew-arrow-btn"
            aria-label="Previous team member"
            onClick={() => stepCrew(-1)}
          >
            ←
          </button>
          <button type="button" className="crew-arrow-btn" aria-label="Next team member" onClick={() => stepCrew(1)}>
            →
          </button>
        </div>
      </div>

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

        <div className="crew-bio-col">
          <span className="crew-counter">
            {String(crewIndex + 1).padStart(2, '0')} / {String(TEAM_MEMBERS.length).padStart(2, '0')}
          </span>
          <h3 className="crew-person-name">{activeMember.name}</h3>
          <p className="crew-person-role">{activeMember.role}</p>
          <p className="crew-person-bio">{activeMember.bio}</p>
          <p className="crew-person-coord">Born at: {formatCoord(activeMember.lat, activeMember.lon, 4)}</p>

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
                <span className="crew-social-arrow" aria-hidden="true">
                  ↗
                </span>
              </a>
            ))}
          </nav>
        </div>
      </div>

      <div className="credits-colophon">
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
