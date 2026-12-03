import * as React from "react"
import {
  DownloadIcon,
  LayersIcon,
  PlayIcon,
  SlidersHorizontalIcon,
} from "lucide-react"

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
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { Skeleton } from "@/components/ui/skeleton"
import { Slider } from "@/components/ui/slider"
import { Spinner } from "@/components/ui/spinner"
import { Switch } from "@/components/ui/switch"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import type {
  BackboneKey,
  ExampleItem,
  GenSirrBackend,
  GenSirrQuant,
  GenSirrStatus,
  MethodKey,
  SelectedImageSource,
  SeparateResponse,
  TtaMode,
} from "@/types/sirr"

type ViewMode = "slider" | "t" | "r" | "mask" | "triptych"

const METHOD_ITEMS: { value: MethodKey; label: string }[] = [
  { value: "adaptive", label: "Adaptive Pipeline (Ours)" },
  { value: "rdnet", label: "RDNet (CVPR 2025)" },
  { value: "dsit", label: "DSIT (NeurIPS 2024)" },
  { value: "dsrnet", label: "DSRNet (ICCV 2023)" },
  { value: "relative_smoothness", label: "Relative Smoothness (CPU)" },
]

function downloadDataUrl(dataUrl: string, filename: string) {
  const link = document.createElement("a")
  link.href = dataUrl
  link.download = filename
  link.click()
}

interface SingleStudioProps {
  examples: ExampleItem[]
  source: SelectedImageSource | null
  onSourceChange: (next: SelectedImageSource | null) => void
  pasteNotice?: string | null
}

export function SingleStudio({
  examples,
  source,
  onSourceChange,
  pasteNotice,
}: SingleStudioProps) {
  const [method, setMethod] = React.useState<MethodKey>("adaptive")
  const [backbone, setBackbone] = React.useState<BackboneKey>("rdnet")
  const [passes, setPasses] = React.useState<number>(2)
  const [ttaMode, setTtaMode] = React.useState<TtaMode>("hflip")
  const [useGuidedMask, setUseGuidedMask] = React.useState(false)
  const [tauLow, setTauLow] = React.useState(0.01)
  const [tauHigh, setTauHigh] = React.useState(0.06)
  const [tileSize, setTileSize] = React.useState(1280)
  const [boostReflection, setBoostReflection] = React.useState(true)

  // Optional Package 2: GenSIRR (OFF by default)
  const [useGenSirr, setUseGenSirr] = React.useState(false)
  const [genSirrBackend, setGenSirrBackend] =
    React.useState<GenSirrBackend>("hf_space")
  const [genSirrSteps, setGenSirrSteps] = React.useState(28)
  const [genSirrQuant, setGenSirrQuant] = React.useState<GenSirrQuant>("int4")
  const [hfTokenInput, setHfTokenInput] = React.useState("")
  const [savingToken, setSavingToken] = React.useState(false)
  const [genSirrStatus, setGenSirrStatus] =
    React.useState<GenSirrStatus | null>(null)

  React.useEffect(() => {
    fetch("/api/gensirr/status")
      .then((r) => (r.ok ? r.json() : null))
      .then((d: GenSirrStatus | null) => {
        if (d) setGenSirrStatus(d)
      })
      .catch(() => {})
  }, [])

  const handleSaveToken = async () => {
    setSavingToken(true)
    try {
      const form = new FormData()
      form.append("token", hfTokenInput.trim())
      const resp = await fetch("/api/gensirr/token", {
        method: "POST",
        body: form,
      })
      if (resp.ok) {
        const updated: GenSirrStatus = await resp.json()
        setGenSirrStatus(updated)
        setHfTokenInput("")
      }
    } finally {
      setSavingToken(false)
    }
  }

  const [viewMode, setViewMode] = React.useState<ViewMode>("slider")
  const [loading, setLoading] = React.useState(false)
  const [errorState, setErrorState] = React.useState<{
    key: string
    message: string
  } | null>(null)
  const [resultState, setResultState] = React.useState<{
    key: string
    data: SeparateResponse
  } | null>(null)

  const currentKey = source?.previewUrl ?? ""
  const result =
    resultState && resultState.key === currentKey ? resultState.data : null
  const error =
    errorState && errorState.key === currentKey ? errorState.message : null

  const isAdaptive = method === "adaptive"
  const isDL = method !== "relative_smoothness"

  const handleRun = async () => {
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
      form.append("method", method)
      form.append("backbone", backbone)
      form.append("passes", String(passes))
      form.append("tta_mode", ttaMode)
      form.append("use_guided_mask", String(useGuidedMask))
      form.append("tau_low", String(tauLow))
      form.append("tau_high", String(tauHigh))
      form.append("tile_size", String(tileSize))
      form.append("boost_reflection", String(boostReflection))
      form.append("use_gensirr", String(useGenSirr))
      if (useGenSirr) {
        form.append("gensirr_backend", genSirrBackend)
        form.append("gensirr_steps", String(genSirrSteps))
        form.append("gensirr_quant", genSirrQuant)
        if (hfTokenInput.trim()) {
          form.append("hf_token", hfTokenInput.trim())
        }
      }

      const resp = await fetch("/api/separate", { method: "POST", body: form })
      if (!resp.ok) {
        const msg = await resp.json().catch(() => ({}))
        throw new Error(msg.detail || `Lỗi máy chủ (${resp.status})`)
      }
      const data: SeparateResponse = await resp.json()
      setResultState({ key: runKey, data })
      if (viewMode === "mask" && !data.mask_url) {
        setViewMode("slider")
      }
    } catch (err) {
      setErrorState({
        key: runKey,
        message: err instanceof Error ? err.message : "Không thể xử lý ảnh.",
      })
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="grid min-h-[calc(100svh-3.5rem)] grid-cols-1 lg:grid-cols-[300px_1fr]">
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
              {!useGenSirr && (
                <>
                  <Field>
                    <FieldLabel>Phương pháp</FieldLabel>
                    <Select
                      items={METHOD_ITEMS}
                      value={method}
                      onValueChange={(v) => {
                        if (v) setMethod(v as MethodKey)
                      }}
                    >
                      <SelectTrigger className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent alignItemWithTrigger={false}>
                        <SelectGroup>
                          {METHOD_ITEMS.map((item) => (
                            <SelectItem key={item.value} value={item.value}>
                              {item.label}
                            </SelectItem>
                          ))}
                        </SelectGroup>
                      </SelectContent>
                    </Select>
                  </Field>

                  {isAdaptive && (
                    <>
                      <Field>
                        <FieldLabel>Backbone</FieldLabel>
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
                          <ToggleGroupItem value="3" className="flex-1">
                            3 lượt
                          </ToggleGroupItem>
                        </ToggleGroup>
                      </Field>

                      <Field>
                        <FieldLabel>TTA</FieldLabel>
                        <ToggleGroup
                          variant="outline"
                          spacing={0}
                          className="w-full"
                          value={[ttaMode]}
                          onValueChange={(v) => {
                            if (v.length > 0) setTtaMode(v[0] as TtaMode)
                          }}
                        >
                          <ToggleGroupItem value="none" className="flex-1">
                            Không
                          </ToggleGroupItem>
                          <ToggleGroupItem value="hflip" className="flex-1">
                            Lật ngang
                          </ToggleGroupItem>
                          <ToggleGroupItem value="dihedral4" className="flex-1">
                            4 hướng
                          </ToggleGroupItem>
                        </ToggleGroup>
                      </Field>

                      <Field orientation="horizontal" className="justify-between">
                        <FieldLabel htmlFor="guided-mask-switch">
                          Guided Mask
                        </FieldLabel>
                        <Switch
                          id="guided-mask-switch"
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
                    </>
                  )}

                  {isDL && (
                    <Field>
                      <div className="flex items-center justify-between text-xs">
                        <FieldLabel className="text-xs">Tile tối đa</FieldLabel>
                        <span className="font-mono text-muted-foreground tabular-nums">
                          {tileSize} px
                        </span>
                      </div>
                      <Slider
                        min={512}
                        max={1536}
                        step={128}
                        value={[tileSize]}
                        onValueChange={(v) =>
                          setTileSize(Array.isArray(v) ? v[0] : v)
                        }
                      />
                    </Field>
                  )}
                </>
              )}

              <Separator />

              <Field orientation="horizontal" className="justify-between">
                <div className="flex flex-col gap-0.5">
                  <FieldLabel htmlFor="gensirr-switch">
                    GenSIRR (Diffusion)
                  </FieldLabel>
                  <span className="text-[11px] text-muted-foreground">
                    Tùy chọn cho phản xạ cực sắc nét
                  </span>
                </div>
                <Switch
                  id="gensirr-switch"
                  checked={useGenSirr}
                  onCheckedChange={setUseGenSirr}
                />
              </Field>

              {useGenSirr && (
                <div className="flex flex-col gap-3 rounded-lg border bg-background p-3">
                  <Field>
                    <FieldLabel className="text-xs">Nguồn chạy</FieldLabel>
                    <ToggleGroup
                      variant="outline"
                      spacing={0}
                      className="w-full"
                      value={[genSirrBackend]}
                      onValueChange={(v) => {
                        if (v.length > 0) {
                          const next = v[0] as GenSirrBackend
                          setGenSirrBackend(next)
                          setGenSirrSteps(next === "local_quantized" ? 20 : 28)
                        }
                      }}
                    >
                      <ToggleGroupItem value="hf_space" className="flex-1 text-xs">
                        HF Space API
                      </ToggleGroupItem>
                      <ToggleGroupItem
                        value="local_quantized"
                        className="flex-1 text-xs"
                      >
                        Local (4/8-bit)
                      </ToggleGroupItem>
                    </ToggleGroup>
                  </Field>

                  {genSirrBackend === "local_quantized" && (
                    <>
                      <Field>
                        <FieldLabel className="text-xs">Lượng tử hóa</FieldLabel>
                        <ToggleGroup
                          variant="outline"
                          spacing={0}
                          className="w-full"
                          value={[genSirrQuant]}
                          onValueChange={(v) => {
                            if (v.length > 0)
                              setGenSirrQuant(v[0] as GenSirrQuant)
                          }}
                        >
                          <ToggleGroupItem value="int4" className="flex-1 text-xs">
                            INT4 (~6.5GB)
                          </ToggleGroupItem>
                          <ToggleGroupItem value="fp8" className="flex-1 text-xs">
                            FP8 (~12GB)
                          </ToggleGroupItem>
                        </ToggleGroup>
                      </Field>

                      <div className="rounded-md bg-muted/60 px-2.5 py-2 text-[11px] text-muted-foreground">
                        {genSirrStatus?.local_ready ? (
                          <span className="font-medium text-emerald-600 dark:text-emerald-400">
                            Đã sẵn sàng checkpoint GenSIRR local.
                          </span>
                        ) : (
                          <span>
                            Chưa tải checkpoint (~22.6 GB). Chạy:{" "}
                            <code className="font-mono text-[10px]">
                              scripts\download_gensirr.py
                            </code>
                          </span>
                        )}
                      </div>
                    </>
                  )}

                  <Field>
                    <div className="flex items-center justify-between text-xs">
                      <FieldLabel className="text-xs">Bước khuếch tán</FieldLabel>
                      <span className="font-mono text-muted-foreground tabular-nums">
                        {genSirrSteps}
                      </span>
                    </div>
                    <Slider
                      min={8}
                      max={30}
                      step={2}
                      value={[genSirrSteps]}
                      onValueChange={(v) =>
                        setGenSirrSteps(Array.isArray(v) ? v[0] : v)
                      }
                    />
                  </Field>

                  <Field>
                    <div className="flex items-center justify-between text-xs">
                      <FieldLabel className="text-xs">HF Token (Read)</FieldLabel>
                      <Badge
                        variant={
                          genSirrStatus?.hf_token_configured
                            ? "secondary"
                            : "outline"
                        }
                        className="text-[10px]"
                      >
                        {genSirrStatus?.hf_token_configured
                          ? genSirrStatus.hf_token_masked
                          : "Chưa lưu"}
                      </Badge>
                    </div>
                    <div className="flex gap-1.5">
                      <input
                        type="password"
                        value={hfTokenInput}
                        onChange={(e) => setHfTokenInput(e.target.value)}
                        placeholder="hf_..."
                        className="h-8 min-w-0 flex-1 rounded-md border bg-background px-2 text-xs outline-none focus:ring-1 focus:ring-ring"
                      />
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={savingToken}
                        onClick={handleSaveToken}
                      >
                        Lưu
                      </Button>
                    </div>
                  </Field>
                </div>
              )}

              <Field orientation="horizontal" className="justify-between">
                <FieldLabel htmlFor="boost-r-switch">
                  Tăng sáng R (2x)
                </FieldLabel>
                <Switch
                  id="boost-r-switch"
                  checked={boostReflection}
                  onCheckedChange={setBoostReflection}
                />
              </Field>
            </FieldGroup>

            <Button
              type="button"
              size="lg"
              disabled={!source || loading}
              onClick={handleRun}
              className="w-full"
            >
              {loading ? (
                <>
                  <Spinner data-icon="inline-start" />
                  Đang xử lý
                </>
              ) : (
                <>
                  <PlayIcon data-icon="inline-start" />
                  Tách lớp
                </>
              )}
            </Button>
          </div>
        </ScrollArea>
      </aside>

      <section className="flex min-w-0 flex-col">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b bg-card px-4 py-2.5">
          <ToggleGroup
            variant="outline"
            size="sm"
            spacing={0}
            value={[viewMode]}
            onValueChange={(v) => {
              if (v.length > 0) setViewMode(v[0] as ViewMode)
            }}
          >
            <ToggleGroupItem value="slider" disabled={!result}>
              Trượt
            </ToggleGroupItem>
            <ToggleGroupItem value="t" disabled={!result}>
              Lớp T
            </ToggleGroupItem>
            <ToggleGroupItem value="r" disabled={!result}>
              Lớp R
            </ToggleGroupItem>
            <ToggleGroupItem
              value="mask"
              disabled={!result || !result.mask_url}
            >
              Mask M
            </ToggleGroupItem>
            <ToggleGroupItem value="triptych" disabled={!result}>
              3 lớp
            </ToggleGroupItem>
          </ToggleGroup>

          <div className="flex items-center gap-2">
            {result && (
              <div className="flex flex-wrap items-center gap-1.5 font-mono text-xs text-muted-foreground tabular-nums">
                <Badge variant="secondary">
                  {result.width}×{result.height}
                </Badge>
                <Badge variant="outline">{result.elapsed_ms.toFixed(1)} ms</Badge>
                <span className="hidden sm:inline">{result.hardware}</span>
                {result.mask_mean !== null && (
                  <span className="hidden md:inline">
                    · M {result.mask_mean.toFixed(3)}
                  </span>
                )}
              </div>
            )}

            {result && (
              <div className="flex items-center gap-1">
                <Button
                  variant="ghost"
                  size="xs"
                  onClick={() =>
                    downloadDataUrl(result.t_url, `${result.method}_T.png`)
                  }
                >
                  <DownloadIcon data-icon="inline-start" />
                  Lớp T
                </Button>
                <Button
                  variant="ghost"
                  size="xs"
                  onClick={() =>
                    downloadDataUrl(result.r_url, `${result.method}_R.png`)
                  }
                >
                  <DownloadIcon data-icon="inline-start" />
                  Lớp R
                </Button>
              </div>
            )}
          </div>
        </div>

        <div className="stage-surface flex flex-1 flex-col items-center justify-center p-4 lg:p-6">
          {error && (
            <Alert variant="destructive" className="mb-4 max-w-lg">
              <AlertTitle>Lỗi xử lý</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          {loading ? (
            <div className="flex w-full max-w-3xl flex-col items-center gap-3">
              <Skeleton className="aspect-[4/3] w-full rounded-lg border" />
              <div className="flex items-center gap-2 text-xs text-muted-foreground">
                <Spinner />
                <span>Đang tách lớp T và R</span>
              </div>
            </div>
          ) : result ? (
            viewMode === "slider" ? (
              <ImageCompareSlider
                beforeUrl={result.input_url}
                afterUrl={result.t_url}
                beforeLabel="Gốc I"
                afterLabel={`${result.method_label} · T`}
              />
            ) : viewMode === "t" ? (
              <img
                src={result.t_url}
                alt="Lớp truyền qua T"
                className="max-h-[68vh] max-w-full rounded-lg border bg-card object-contain"
              />
            ) : viewMode === "r" ? (
              <img
                src={result.r_url}
                alt="Lớp phản xạ R"
                className="max-h-[68vh] max-w-full rounded-lg border bg-card object-contain"
              />
            ) : viewMode === "mask" && result.mask_url ? (
              <img
                src={result.mask_url}
                alt="Mặt nạ Guided Filter M"
                className="max-h-[68vh] max-w-full rounded-lg border bg-card object-contain"
              />
            ) : (
              <div className="grid w-full max-w-5xl grid-cols-1 gap-3 md:grid-cols-3">
                <div className="flex flex-col gap-1.5 rounded-lg border bg-card p-2">
                  <span className="text-xs font-medium text-muted-foreground">
                    Lớp truyền qua T
                  </span>
                  <img
                    src={result.t_url}
                    alt="Lớp T"
                    className="aspect-[4/3] w-full rounded-md object-contain"
                  />
                </div>
                <div className="flex flex-col gap-1.5 rounded-lg border bg-card p-2">
                  <span className="text-xs font-medium text-muted-foreground">
                    Lớp phản xạ R
                  </span>
                  <img
                    src={result.r_url}
                    alt="Lớp R"
                    className="aspect-[4/3] w-full rounded-md object-contain"
                  />
                </div>
                <div className="flex flex-col gap-1.5 rounded-lg border bg-card p-2">
                  <span className="text-xs font-medium text-muted-foreground">
                    {result.mask_url ? "Mặt nạ mềm M" : "Ảnh gốc I"}
                  </span>
                  <img
                    src={result.mask_url || result.input_url}
                    alt={result.mask_url ? "Mask M" : "Input I"}
                    className="aspect-[4/3] w-full rounded-md object-contain"
                  />
                </div>
              </div>
            )
          ) : source ? (
            <div className="flex flex-col items-center gap-3">
              <img
                src={source.previewUrl}
                alt={source.label}
                className="max-h-[64vh] max-w-full rounded-lg border bg-card object-contain"
              />
              <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <SlidersHorizontalIcon className="size-3.5" />
                <span>Sẵn sàng tách lớp</span>
              </div>
            </div>
          ) : (
            <Empty className="max-w-sm border bg-card">
              <EmptyHeader>
                <EmptyMedia variant="icon">
                  <LayersIcon />
                </EmptyMedia>
                <EmptyTitle>Chưa có ảnh đầu vào</EmptyTitle>
              </EmptyHeader>
            </Empty>
          )}
        </div>
      </section>
    </div>
  )
}
