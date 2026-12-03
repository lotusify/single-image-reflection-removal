import * as React from "react"
import { ImageUpIcon, XIcon } from "lucide-react"

import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Field, FieldLabel } from "@/components/ui/field"
import { cn } from "@/lib/utils"
import type { ExampleItem, SelectedImageSource } from "@/types/sirr"

interface ImagePickerProps {
  examples: ExampleItem[]
  value: SelectedImageSource | null
  onChange: (next: SelectedImageSource | null) => void
  pasteNotice?: string | null
}

export function ImagePicker({
  examples,
  value,
  onChange,
  pasteNotice,
}: ImagePickerProps) {
  const inputRef = React.useRef<HTMLInputElement>(null)
  const [dragActive, setDragActive] = React.useState(false)

  const handleFile = React.useCallback(
    (file: File | undefined) => {
      if (!file) return
      const previewUrl = URL.createObjectURL(file)
      onChange({
        kind: "file",
        file,
        previewUrl,
        label: file.name,
      })
    },
    [onChange]
  )

  const handleSelectExample = (ex: ExampleItem) => {
    onChange({
      kind: "example",
      example: ex,
      previewUrl: ex.image_url,
      label: ex.label,
    })
  }

  return (
    <div className="flex flex-col gap-3">
      <Field>
        <div className="flex items-center justify-between">
          <FieldLabel>Ảnh đầu vào</FieldLabel>
          {value && (
            <Button
              type="button"
              variant="ghost"
              size="xs"
              onClick={() => onChange(null)}
            >
              <XIcon data-icon="inline-start" />
              Bỏ chọn
            </Button>
          )}
        </div>

        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            handleFile(e.target.files?.[0])
            e.target.value = ""
          }}
        />

        <div
          role="button"
          tabIndex={0}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault()
              inputRef.current?.click()
            }
          }}
          onDragOver={(e) => {
            e.preventDefault()
            setDragActive(true)
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragActive(false)
            handleFile(e.dataTransfer.files?.[0])
          }}
          className={cn(
            "group relative flex cursor-pointer items-center gap-3 overflow-hidden rounded-lg border border-dashed bg-background p-2.5 transition-colors hover:border-primary/50 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
            dragActive && "border-primary bg-accent/40"
          )}
        >
          {value ? (
            <>
              <img
                src={value.previewUrl}
                alt={value.label}
                className="size-12 shrink-0 rounded-md border object-cover"
              />
              <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                <span className="truncate text-sm font-medium">
                  {value.label}
                </span>
                <span className="text-xs text-muted-foreground">
                  {value.kind === "example" && value.example
                    ? value.example.dataset
                    : "Tệp cục bộ"}
                </span>
              </div>
              <Badge variant="outline" className="shrink-0">
                Đổi ảnh
              </Badge>
            </>
          ) : (
            <div className="flex w-full items-center justify-center gap-2 py-4 text-xs text-muted-foreground">
              <ImageUpIcon className="size-4 text-muted-foreground" />
              <span>Kéo thả, chọn ảnh hoặc dán từ clipboard</span>
            </div>
          )}
        </div>

        {pasteNotice && (
          <p className="text-xs text-muted-foreground">{pasteNotice}</p>
        )}
      </Field>

      {examples.length > 0 && (
        <Field>
          <FieldLabel>Mẫu nhanh</FieldLabel>
          <div className="grid grid-cols-4 gap-1.5">
            {examples.map((ex) => {
              const active =
                value?.kind === "example" && value.example?.id === ex.id
              return (
                <button
                  key={ex.id}
                  type="button"
                  onClick={() => handleSelectExample(ex)}
                  title={`${ex.label} (${ex.dataset})`}
                  className={cn(
                    "relative overflow-hidden rounded-md border bg-muted transition-[opacity,border-color,box-shadow] focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
                    active
                      ? "border-primary ring-2 ring-primary/30"
                      : "opacity-85 hover:opacity-100"
                  )}
                >
                  <img
                    src={ex.thumb_url}
                    alt={ex.label}
                    loading="lazy"
                    className="aspect-square w-full object-cover"
                  />
                  <span className="absolute inset-x-0 bottom-0 truncate bg-neutral-950/75 px-1.5 py-0.5 text-[11px] leading-tight font-medium text-white">
                    {ex.label}
                  </span>
                </button>
              )
            })}
          </div>
        </Field>
      )}
    </div>
  )
}
