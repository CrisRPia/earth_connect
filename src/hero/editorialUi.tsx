import { Tooltip } from '@base-ui/react/tooltip'
import NumberFlow, { type Format, NumberFlowGroup } from '@number-flow/react'
import type { ReactElement, ReactNode } from 'react'

/** Minimal obsidian + hairline tooltip portaled above the hero scroll layer. */
export function EdTooltip({
  label,
  side = 'top',
  children,
}: {
  label: ReactNode
  side?: 'top' | 'bottom' | 'left' | 'right'
  children: ReactElement
}) {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger render={children} />
      <Tooltip.Portal>
        <Tooltip.Positioner className="ed-tooltip-positioner" side={side} sideOffset={8}>
          <Tooltip.Popup className="ed-tooltip-popup">{label}</Tooltip.Popup>
        </Tooltip.Positioner>
      </Tooltip.Portal>
    </Tooltip.Root>
  )
}

const COORD_SPIN_TIMING: EffectTiming = { duration: 480, easing: 'cubic-bezier(0.22, 1, 0.36, 1)' }
const COORD_OPACITY_TIMING: EffectTiming = { duration: 240, easing: 'ease-out' }
const COORD_FORMATS = new Map<number, Format>()

function getCoordFormat(decimals: number): Format {
  let cached = COORD_FORMATS.get(decimals)
  if (!cached) {
    cached = { minimumFractionDigits: decimals, maximumFractionDigits: decimals }
    COORD_FORMATS.set(decimals, cached)
  }
  return cached
}

/** Mechanical rolling-digit coordinate readout powered by NumberFlow. */
export function CoordFlow({ lat, lon, decimals = 2 }: { lat: number; lon: number; decimals?: number }) {
  const format = getCoordFormat(decimals)
  return (
    <NumberFlowGroup>
      <span className="ed-coord-flow">
        <NumberFlow
          value={Math.abs(lat)}
          format={format}
          suffix={lat >= 0 ? '°N,' : '°S,'}
          transformTiming={COORD_SPIN_TIMING}
          spinTiming={COORD_SPIN_TIMING}
          opacityTiming={COORD_OPACITY_TIMING}
          willChange
        />
        <NumberFlow
          value={Math.abs(lon)}
          format={format}
          suffix={lon >= 0 ? '°E' : '°W'}
          transformTiming={COORD_SPIN_TIMING}
          spinTiming={COORD_SPIN_TIMING}
          opacityTiming={COORD_OPACITY_TIMING}
          willChange
        />
      </span>
    </NumberFlowGroup>
  )
}
