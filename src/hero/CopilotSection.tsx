import { Tabs } from '@base-ui/react/tabs'
import { ChevronRight, FileCode2, Sparkles } from 'lucide-react'
import { AnimatePresence, m } from 'motion/react'
import { useState } from 'react'
import { COPILOT_EXAMPLES } from './editorialData.ts'
import { highlightWgslLine } from './wgslHighlight.tsx'

const TRACE_EASE = [0.22, 1, 0.36, 1] as const

export function CopilotSection() {
  const [copilotId, setCopilotId] = useState<string>(COPILOT_EXAMPLES[0].id)
  const activeCopilot = COPILOT_EXAMPLES.find(item => item.id === copilotId) ?? COPILOT_EXAMPLES[0]

  return (
    <section className="copilot-section ed-grid" aria-label="Workspace AI assistant">
      <div className="copilot-grid-pattern" aria-hidden="true" />
      <header className="copilot-head">
        <p className="ed-folio">
          <Sparkles className="ed-icon" size={14} strokeWidth={1.75} aria-hidden="true" />
          <span>In development</span>
        </p>
        <h2 className="copilot-heading">Ask in plain language. Edit the shader when you want.</h2>
      </header>

      <p className="copilot-body">
        Describe the terrain or mission constraints you care about—an integrated assistant writes a live GPU scoring
        rule and leaves the shader open to refine.
      </p>

      <Tabs.Root
        className="copilot-switches"
        orientation="vertical"
        value={activeCopilot.id}
        onValueChange={value => setCopilotId(String(value))}
      >
        <Tabs.List className="copilot-switches-list" aria-label="Assistant example prompts">
          {COPILOT_EXAMPLES.map(example => (
            <Tabs.Tab key={example.id} value={example.id} className="copilot-switch-btn">
              <span>{example.label}</span>
            </Tabs.Tab>
          ))}
          <Tabs.Indicator className="ed-tab-rail-indicator" />
        </Tabs.List>
      </Tabs.Root>

      <div className="copilot-trace-slot" role="tabpanel" aria-label={activeCopilot.label}>
        <AnimatePresence mode="wait" initial={false}>
          <m.div
            key={activeCopilot.id}
            className="copilot-trace"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.24, ease: TRACE_EASE }}
          >
            <blockquote className="copilot-prompt">
              <ChevronRight className="copilot-chevron" size={20} strokeWidth={2} aria-hidden="true" />
              <p className="copilot-prompt-text">{activeCopilot.prompt}</p>
            </blockquote>

            <ol className="copilot-steps">
              {activeCopilot.steps.map((step, idx) => (
                <m.li
                  key={step.call}
                  className="copilot-step"
                  initial={{ opacity: 0, x: -6 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ duration: 0.26, delay: 0.05 + idx * 0.055, ease: TRACE_EASE }}
                >
                  <span className="copilot-step-call">{step.call}</span>
                  <span className="copilot-step-detail">{step.detail}</span>
                </m.li>
              ))}
            </ol>

            <div className="copilot-diff">
              <p className="copilot-diff-meta">
                <FileCode2 className="ed-icon" size={14} strokeWidth={1.75} aria-hidden="true" />
                <span className="copilot-diff-file">{activeCopilot.file}</span>
              </p>
              <pre className="copilot-snippet">
                <code>
                  {activeCopilot.snippet.map((line, idx) => (
                    <span
                      key={`${activeCopilot.id}-${idx}`}
                      className="copilot-snippet-line"
                      data-added={line.added ? 'true' : undefined}
                    >
                      <span className="copilot-snippet-mark" aria-hidden="true">
                        {line.added ? '+' : ' '}
                      </span>
                      <span className="atlas-code-src">{highlightWgslLine(line.code, idx)}</span>
                    </span>
                  ))}
                </code>
              </pre>
            </div>
          </m.div>
        </AnimatePresence>
      </div>
    </section>
  )
}
