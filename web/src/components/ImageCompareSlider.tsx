import * as React from "react"
import { GripVerticalIcon } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { cn } from "@/lib/utils"

interface ImageCompareSliderProps {
  beforeUrl: string
  afterUrl: string
  beforeLabel?: string
  afterLabel?: string
  className?: string
}

export function ImageCompareSlider({
  beforeUrl,
  afterUrl,
  beforeLabel = "Gốc I",
  afterLabel = "Lớp T",
  className,
}: ImageCompareSliderProps) {
  const containerRef = React.useRef<HTMLDivElement>(null)
  const [position, setPosition] = React.useState(52)
  const [dragging, setDragging] = React.useState(false)

  const updateFromClientX = React.useCallback((clientX: number) => {
    const el = containerRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    if (rect.width <= 0) return
    const pct = ((clientX - rect.left) / rect.width) * 100
    setPosition(Math.max(0, Math.min(100, pct)))
  }, [])

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId)
    setDragging(true)
    updateFromClientX(e.clientX)
  }

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return
    updateFromClientX(e.clientX)
  }

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragging) {
      e.currentTarget.releasePointerCapture(e.pointerId)
      setDragging(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const step = e.shiftKey ? 10 : 2
    if (e.key === "ArrowLeft") {
      e.preventDefault()
      setPosition((p) => Math.max(0, p - step))
    } else if (e.key === "ArrowRight") {
      e.preventDefault()
      setPosition((p) => Math.min(100, p + step))
    }
  }

  return (
    <div
      ref={containerRef}
      role="slider"
      tabIndex={0}
      aria-label="Thanh trượt so sánh trước và sau"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(position)}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      onKeyDown={handleKeyDown}
      className={cn(
        "relative inline-flex max-h-full max-w-full cursor-ew-resize overflow-hidden rounded-lg border bg-card select-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
        className
      )}
    >
      <img
        src={afterUrl}
        alt={afterLabel}
        draggable={false}
        className="block max-h-[68vh] w-auto max-w-full object-contain"
      />

      <div
        className="pointer-events-none absolute inset-0"
        style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
      >
        <img
          src={beforeUrl}
          alt={beforeLabel}
          draggable={false}
          className="block size-full object-contain"
        />
      </div>

      <div
        className="pointer-events-none absolute inset-y-0"
        style={{ left: `${position}%` }}
      >
        <div className="h-full w-px -translate-x-1/2 bg-white/90 shadow-sm" />
        <div
          className={cn(
            "absolute top-1/2 flex size-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-border bg-background/95 text-foreground shadow-md backdrop-blur-sm transition-transform duration-150",
            dragging && "scale-105"
          )}
        >
          <GripVerticalIcon className="size-3.5" />
        </div>
      </div>

      <Badge
        variant="secondary"
        className="pointer-events-none absolute bottom-3 left-3 bg-background/85 backdrop-blur-sm"
      >
        {beforeLabel}
      </Badge>
      <Badge
        variant="secondary"
        className="pointer-events-none absolute right-3 bottom-3 bg-background/85 backdrop-blur-sm"
      >
        {afterLabel}
      </Badge>
    </div>
  )
}
