export function observeSection(
  section: HTMLElement | null,
  root: HTMLElement | null,
  rootMargin: string,
  onVisibility: (visible: boolean) => void,
) {
  if (!section || typeof IntersectionObserver === 'undefined') return
  const observer = new IntersectionObserver(
    entries => {
      for (const entry of entries) {
        if (entry.target === section) onVisibility(entry.isIntersecting)
      }
    },
    { root, rootMargin, threshold: 0.01 },
  )
  observer.observe(section)
  return () => observer.disconnect()
}
