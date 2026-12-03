import * as React from "react"
import { Columns3Icon, PlayIcon } from "lucide-react"

import { ImageCompareSlider } from "@/components/ImageCompareSlider"
import { ImagePicker } from "@/components/ImagePicker"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Empty,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty"
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Separator } from "@/components/ui/separator"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { cn } from "@/lib/utils"
import type {
  BackboneKey,
  CompareResponse,
  ExampleItem,
  MethodKey,
  SelectedImageSource,
} from "@/types/sirr"

interface CompareStudioProps {
  examples: ExampleItem[]
  source: SelectedImageSource | null
  onSourceChange: (next: SelectedImageSource | null) => void
  pasteNotice?: string | null
}

export function CompareStudio({
  examples,
  source,
  onSourceChange,
  pasteNotice,
}: CompareStudioProps) {
  const [backbone, setBackbone] = React.useState<BackboneKey>("rdnet")
  const [passes, setPasses] = React.useState<number>(2)
  const [useGuidedMask, setUseGuidedMask] = React.useState(false)
  const [tauLow, setTauLow] = React.useState(0.01)
  const [tauHigh, setTauHigh] = React.useState(0.06)
  const [boostReflection, setBoostReflection] = React.useState(true)

  const [loading, setLoading] = React.useState(false)
  const [errorState, setErrorState] = React.useState<{
    key: string
    message: string
  } | null>(null)
  const [dataState, setDataState] = React.useState<{
    key: string
    data: CompareResponse
  } | null>(null)
  const [activeKey, setActiveKey] = React.useState<MethodKey>("adaptive")

  const currentKey = source?.previewUrl ?? ""
  const data =
    dataState && dataState.key === currentKey ? dataState.data : null
  const error =
    errorState && errorState.key === currentKey ? errorState.message : null

  const handleCompare = async () => {
    if (!source) return
    const runKey = source.previewUrl
    setLoading(true)
    setErrorState(null)
    try {
      const form = new FormData()
      if (source.kind === "file" && source.file) {
        form.append("file", source.file)
      } else if (source.kind === "example" && source.example) {
        form.append("example_id", source.example.id)
      }
      form.append("adaptive_backbone", backbone)
      form.append("passes", String(passes))
      form.append("use_guided_mask", String(useGuidedMask))
      form.append("tau_low", String(tauLow))
      form.append("tau_high", String(tauHigh))
      form.append("tile_size", "1280")
      form.append("boost_reflection", String(boostReflection))

      const resp = await fetch("/api/compare", { method: "POST", body: form })
      if (!resp.ok) {
        const msg = await resp.json().catch(() => ({}))
        throw new Error(msg.detail || `Lỗi máy chủ (${resp.status})`)
      }
      const res: CompareResponse = await resp.json()
      setDataState({ key: runKey, data: res })
      setActiveKey("adaptive")
    } catch (err) {
      setErrorState({
        key: runKey,
        message: err instanceof Error ? err.message : "Không thể chạy so sánh.",
      })
    } finally {
      setLoading(false)
    }
  }

  const activeItem = data?.results.find((r) => r.key === activeKey) ?? data?.results[0]

  return (
    <div className="grid min-h-[calc(100svh-3.5rem)] grid-cols-1 lg:grid-cols-[288px_1fr]">
      <aside className="border-b bg-sidebar lg:border-r lg:border-b-0">
        <ScrollArea className="h-full">
          <div className="flex flex-col gap-5 p-4">
            <ImagePicker
              examples={examples}
              value={source}
              onChange={onSourceChange}
              pasteNotice={pasteNotice}
            />

            <Separator />

            <FieldGroup className="gap-4">
              <Field>
                <FieldLabel>Backbone Adaptive</FieldLabel>
                <ToggleGroup
                  variant="outline"
                  spacing={0}
                  className="w-full"
                  value={[backbone]}
                  onValueChange={(v) => {
                    if (v.length > 0) setBackbone(v[0] as BackboneKey)
                  }}
                >
                  <ToggleGroupItem value="rdnet" className="flex-1">
                    RDNet
                  </ToggleGroupItem>
                  <ToggleGroupItem value="dsit" className="flex-1">
                    DSIT
                  </ToggleGroupItem>
                  <ToggleGroupItem value="dsrnet" className="flex-1">
                    DSRNet
                  </ToggleGroupItem>
                </ToggleGroup>
              </Field>

              <Field>
                <FieldLabel>Số lượt khử (Passes)</FieldLabel>
                <ToggleGroup
                  variant="outline"
                  spacing={0}
                  className="w-full"
                  value={[String(passes)]}
                  onValueChange={(v) => {
                    if (v.length > 0) setPasses(Number(v[0]))
                  }}
                >
                  <ToggleGroupItem value="1" className="flex-1">
                    1 lượt
                  </ToggleGroupItem>
                  <ToggleGroupItem value="2" className="flex-1">
                    2 lượt
                  </ToggleGroupItem>
                </ToggleGroup>
              </Field>

              <Field orientation="horizontal" className="justify-between">
                <FieldLabel htmlFor="cmp-guided-mask">Guided Mask</FieldLabel>
                <Switch
                  id="cmp-guided-mask"
                  checked={useGuidedMask}
                  onCheckedChange={setUseGuidedMask}
                />
              </Field>

              {useGuidedMask && (
                <div className="flex flex-col gap-3 rounded-lg border bg-background p-3">
                  <Field>
                    <div className="flex items-center justify-between text-xs">
                      <FieldLabel className="text-xs">tau_low</FieldLabel>
                      <span className="font-mono text-muted-foreground tabular-nums">
                        {tauLow.toFixed(3)}
                      </span>
                    </div>
                    <Slider
                      min={0}
                      max={0.05}
                      step={0.005}
                      value={[tauLow]}
                      onValueChange={(v) => {
                        const next = Array.isArray(v) ? v[0] : v
                        setTauLow(next)
                        if (tauHigh <= next) {
                          setTauHigh(Number((next + 0.01).toFixed(3)))
                        }
                      }}
                    />
                  </Field>

                  <Field>
                    <div className="flex items-center justify-between text-xs">
                      <FieldLabel className="text-xs">tau_high</FieldLabel>
                      <span className="font-mono text-muted-foreground tabular-nums">
                        {tauHigh.toFixed(3)}
                      </span>
                    </div>
                    <Slider
                      min={0.01}
                      max={0.2}
                      step={0.005}
                      value={[tauHigh]}
                      onValueChange={(v) => {
                        const next = Array.isArray(v) ? v[0] : v
                        setTauHigh(Math.max(tauLow + 0.005, next))
                      }}
                    />
                  </Field>
                </div>
              )}

              <Field orientation="horizontal" className="justify-between">
                <FieldLabel htmlFor="cmp-boost-r">Tăng sáng R (2x)</FieldLabel>
                <Switch
                  id="cmp-boost-r"
                  checked={boostReflection}
                  onCheckedChange={setBoostReflection}
                />
              </Field>
            </FieldGroup>

            <Button
              type="button"
              size="lg"
              disabled={!source || loading}
              onClick={handleCompare}
              className="w-full"
            >
              {loading ? (
                <>
                  <Spinner data-icon="inline-start" />
                  Đang so sánh
                </>
              ) : (
                <>
                  <PlayIcon data-icon="inline-start" />
                  So sánh 5 phương pháp
                </>
              )}
            </Button>
          </div>
        </ScrollArea>
      </aside>

      <section className="stage-surface flex min-w-0 flex-col gap-4 p-4 lg:p-6">
        {error && (
          <Alert variant="destructive">
            <AlertTitle>Lỗi xử lý</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {loading ? (
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
            {Array.from({ length: 6 }).map((_, idx) => (
              <Skeleton key={idx} className="aspect-[4/3] w-full rounded-lg border" />
            ))}
          </div>
        ) : data && activeItem ? (
          <div className="flex flex-col gap-5">
            <div className="flex flex-col items-center gap-2 rounded-xl border bg-card p-3">
              <div className="flex w-full items-center justify-between px-1">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium">{activeItem.label}</span>
                  <Badge variant="secondary">{activeItem.tag}</Badge>
                </div>
                <span className="font-mono text-xs text-muted-foreground tabular-nums">
                  {data.width}×{data.height} · {activeItem.elapsed_ms.toFixed(1)} ms
                </span>
              </div>
              <ImageCompareSlider
                beforeUrl={data.input_url}
                afterUrl={activeItem.t_url}
                beforeLabel="Gốc I"
                afterLabel={activeItem.label}
              />
            </div>

            <div className="grid grid-cols-2 gap-3 xl:grid-cols-6">
              <div className="flex flex-col gap-1.5 rounded-lg border bg-card p-2">
                <div className="flex items-center justify-between gap-1 text-xs">
                  <span className="truncate font-medium">Ảnh gốc I</span>
                  <Badge variant="outline">Input</Badge>
                </div>
                <img
                  src={data.input_url}
                  alt="Ảnh gốc"
                  className="aspect-[4/3] w-full rounded-md object-cover"
                />
              </div>

              {data.results.map((item) => {
                const isSelected = item.key === activeItem.key
                return (
                  <button
                    key={item.key}
                    type="button"
                    onClick={() => setActiveKey(item.key)}
                    className={cn(
                      "flex flex-col gap-1.5 rounded-lg border bg-card p-2 text-left transition-colors focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
                      isSelected
                        ? "border-primary ring-2 ring-primary/25"
                        : "hover:border-foreground/30"
                    )}
                  >
                    <div className="flex items-center justify-between gap-1 text-xs">
                      <span className="truncate font-medium">{item.label}</span>
                      <span className="shrink-0 font-mono text-[11px] text-muted-foreground tabular-nums">
                        {item.elapsed_ms.toFixed(0)} ms
                      </span>
                    </div>
                    <img
                      src={item.t_url}
                      alt={item.label}
                      className="aspect-[4/3] w-full rounded-md object-cover"
                    />
                  </button>
                )
              })}
            </div>

            <div className="overflow-hidden rounded-xl border bg-card">
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Phương pháp</TableHead>
                    <TableHead>Nguồn</TableHead>
                    <TableHead>Thiết bị</TableHead>
                    <TableHead className="text-right">Thời gian (ms)</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {data.results.map((item) => (
                    <TableRow
                      key={item.key}
                      onClick={() => setActiveKey(item.key)}
                      className="cursor-pointer"
                    >
                      <TableCell className="font-medium">{item.label}</TableCell>
                      <TableCell>
                        <Badge variant="outline">{item.tag}</Badge>
                      </TableCell>
                      <TableCell className="text-muted-foreground">
                        {item.device}
                      </TableCell>
                      <TableCell className="text-right font-mono tabular-nums">
                        {item.elapsed_ms.toFixed(1)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </div>
          </div>
        ) : (
          <div className="flex flex-1 items-center justify-center">
            <Empty className="max-w-sm border bg-card">
              <EmptyHeader>
                <EmptyMedia variant="icon">
                  <Columns3Icon />
                </EmptyMedia>
                <EmptyTitle>Chọn ảnh và bấm So sánh 5 phương pháp</EmptyTitle>
              </EmptyHeader>
            </Empty>
          </div>
        )}
      </section>
    </div>
  )
}
