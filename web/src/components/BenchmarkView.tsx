import * as React from "react"

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Badge } from "@/components/ui/badge"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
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
import type { BenchmarkData } from "@/types/sirr"

type SliceKey =
  | "Overall"
  | "SIR2-Wild"
  | "SIR2-PostCard"
  | "SIR2-Objects"
  | "Real20"
  | "Nature"
  | "Ablation"

export function BenchmarkView() {
  const [data, setData] = React.useState<BenchmarkData | null>(null)
  const [loading, setLoading] = React.useState(true)
  const [error, setError] = React.useState<string | null>(null)
  const [slice, setSlice] = React.useState<SliceKey>("Overall")

  React.useEffect(() => {
    let active = true
    fetch("/api/benchmark")
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        return res.json()
      })
      .then((json: BenchmarkData) => {
        if (active) setData(json)
      })
      .catch((err) => {
        if (active)
          setError(err instanceof Error ? err.message : "Lỗi tải số liệu.")
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  if (loading) {
    return (
      <div className="mx-auto flex max-w-6xl flex-col gap-4 p-6">
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
          {Array.from({ length: 4 }).map((_, i) => (
            <Skeleton key={i} className="h-24 rounded-xl" />
          ))}
        </div>
        <Skeleton className="h-72 rounded-xl" />
      </div>
    )
  }

  if (error || !data) {
    return (
      <div className="mx-auto max-w-3xl p-6">
        <Alert variant="destructive">
          <AlertTitle>Không tải được bảng thực nghiệm</AlertTitle>
          <AlertDescription>{error || "Chưa có dữ liệu CSV."}</AlertDescription>
        </Alert>
      </div>
    )
  }

  const ours = data.overall.find((r) => r.method.includes("Adaptive"))
  const fastest = [...data.overall].sort((a, b) => a.time_ms - b.time_ms)[0]
  const rows =
    slice === "Overall"
      ? data.overall
      : slice === "Ablation"
        ? []
        : data.by_dataset.filter((r) => r.dataset === slice)

  const bestPsnr =
    rows.length > 0 ? Math.max(...rows.map((r) => r.psnr)) : 0
  const bestSsim =
    rows.length > 0 ? Math.max(...rows.map((r) => r.ssim)) : 0
  const bestLpips =
    rows.length > 0 ? Math.min(...rows.map((r) => r.lpips)) : 0
  const bestTime =
    rows.length > 0 ? Math.min(...rows.map((r) => r.time_ms)) : 0

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-col gap-5 p-4 lg:p-6">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Card className="border-primary/30 bg-primary/5">
          <CardHeader className="pb-1">
            <CardTitle className="text-xs font-medium text-muted-foreground">
              Adaptive PSNR
            </CardTitle>
          </CardHeader>
          <CardContent className="flex items-baseline justify-between gap-2">
            <span className="text-2xl font-semibold tracking-tight tabular-nums">
              {ours ? `${ours.psnr.toFixed(2)} dB` : "—"}
            </span>
            <span className="text-xs text-muted-foreground">494 ảnh</span>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardTitle className="text-xs font-medium text-muted-foreground">
              Adaptive SSIM
            </CardTitle>
          </CardHeader>
          <CardContent className="flex items-baseline justify-between gap-2">
            <span className="text-2xl font-semibold tracking-tight tabular-nums">
              {ours ? ours.ssim.toFixed(4) : "—"}
            </span>
            <span className="text-xs text-muted-foreground">↑ tốt hơn</span>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardTitle className="text-xs font-medium text-muted-foreground">
              Adaptive LPIPS
            </CardTitle>
          </CardHeader>
          <CardContent className="flex items-baseline justify-between gap-2">
            <span className="text-2xl font-semibold tracking-tight tabular-nums">
              {ours ? ours.lpips.toFixed(4) : "—"}
            </span>
            <span className="text-xs text-muted-foreground">↓ tốt hơn</span>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardTitle className="text-xs font-medium text-muted-foreground">
              Nhanh nhất
            </CardTitle>
          </CardHeader>
          <CardContent className="flex items-baseline justify-between gap-2">
            <span className="text-2xl font-semibold tracking-tight tabular-nums">
              {fastest ? `${fastest.time_ms.toFixed(1)} ms` : "—"}
            </span>
            <span className="truncate text-xs text-muted-foreground">
              {fastest?.method}
            </span>
          </CardContent>
        </Card>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2">
        <ToggleGroup
          variant="outline"
          size="sm"
          spacing={0}
          value={[slice]}
          onValueChange={(v) => {
            if (v.length > 0) setSlice(v[0] as SliceKey)
          }}
          className="flex-wrap"
        >
          <ToggleGroupItem value="Overall">Tổng hợp (494)</ToggleGroupItem>
          <ToggleGroupItem value="SIR2-Wild">SIR² Wild</ToggleGroupItem>
          <ToggleGroupItem value="SIR2-PostCard">SIR² Postcard</ToggleGroupItem>
          <ToggleGroupItem value="SIR2-Objects">SIR² Objects</ToggleGroupItem>
          <ToggleGroupItem value="Real20">Real20</ToggleGroupItem>
          <ToggleGroupItem value="Nature">Nature</ToggleGroupItem>
          <ToggleGroupItem value="Ablation">Ablation</ToggleGroupItem>
        </ToggleGroup>
      </div>

      <div className="overflow-hidden rounded-xl border bg-card">
        {slice === "Ablation" ? (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Biến thể (DSIT backbone)</TableHead>
                <TableHead className="text-right">Số ảnh</TableHead>
                <TableHead className="text-right">PSNR (dB)</TableHead>
                <TableHead className="text-right">SSIM</TableHead>
                <TableHead className="text-right">LPIPS</TableHead>
                <TableHead className="text-right">Thời gian (ms)</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {data.ablation.map((row) => (
                <TableRow key={row.variant}>
                  <TableCell className="font-medium">{row.variant}</TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {row.num_images}
                  </TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {row.psnr.toFixed(2)}
                  </TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {row.ssim.toFixed(4)}
                  </TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {row.lpips.toFixed(4)}
                  </TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {row.time_ms.toFixed(1)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        ) : (
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Phương pháp</TableHead>
                <TableHead>Thiết bị</TableHead>
                <TableHead className="text-right">Số ảnh</TableHead>
                <TableHead className="text-right">PSNR (dB)</TableHead>
                <TableHead className="text-right">SSIM</TableHead>
                <TableHead className="text-right">LPIPS</TableHead>
                <TableHead className="text-right">Thời gian (ms)</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((row) => (
                <TableRow key={`${row.dataset}-${row.method}`}>
                  <TableCell className="font-medium">{row.method}</TableCell>
                  <TableCell>
                    <Badge variant="outline">{row.device}</Badge>
                  </TableCell>
                  <TableCell className="text-right font-mono tabular-nums">
                    {row.num_images}
                  </TableCell>
                  <TableCell
                    className={cn(
                      "text-right font-mono tabular-nums",
                      row.psnr === bestPsnr && "font-semibold text-primary"
                    )}
                  >
                    {row.psnr.toFixed(2)}
                  </TableCell>
                  <TableCell
                    className={cn(
                      "text-right font-mono tabular-nums",
                      row.ssim === bestSsim && "font-semibold text-primary"
                    )}
                  >
                    {row.ssim.toFixed(4)}
                  </TableCell>
                  <TableCell
                    className={cn(
                      "text-right font-mono tabular-nums",
                      row.lpips === bestLpips && "font-semibold text-primary"
                    )}
                  >
                    {row.lpips.toFixed(4)}
                  </TableCell>
                  <TableCell
                    className={cn(
                      "text-right font-mono tabular-nums",
                      row.time_ms === bestTime && "font-semibold text-primary"
                    )}
                  >
                    {row.time_ms.toFixed(1)}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </div>
    </div>
  )
}
