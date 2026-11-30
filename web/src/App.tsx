import * as React from "react"
import { LayersIcon, MoonIcon, SunIcon } from "lucide-react"

import { BenchmarkView } from "@/components/BenchmarkView"
import { CompareStudio } from "@/components/CompareStudio"
import { SingleStudio } from "@/components/SingleStudio"
import { useTheme } from "@/components/theme-provider"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "@/components/ui/tooltip"
import type {
  ExampleItem,
  HealthInfo,
  SelectedImageSource,
} from "@/types/sirr"

export function App() {
  const { theme, setTheme } = useTheme()
  const [health, setHealth] = React.useState<HealthInfo | null>(null)
  const [examples, setExamples] = React.useState<ExampleItem[]>([])
  const [sharedSource, setSharedSource] =
    React.useState<SelectedImageSource | null>(null)

  React.useEffect(() => {
    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : null))
      .then((data: HealthInfo | null) => {
        if (data) setHealth(data)
      })
      .catch(() => {})

    fetch("/api/examples")
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { items: ExampleItem[] } | null) => {
        if (data?.items?.length) {
          setExamples(data.items)
          const first = data.items[0]
          setSharedSource({
            kind: "example",
            example: first,
            previewUrl: first.image_url,
            label: first.label,
          })
        }
      })
      .catch(() => {})
  }, [])

  const isDark =
    theme === "dark" ||
    (theme === "system" &&
      typeof window !== "undefined" &&
      window.matchMedia("(prefers-color-scheme: dark)").matches)

  const gpuShort = health?.gpu_name
    ? health.gpu_name.replace("NVIDIA GeForce ", "")
    : "..."

  return (
    <TooltipProvider>
      <Tabs defaultValue="single" className="min-h-svh gap-0 bg-background">
        <header className="sticky top-0 z-20 flex h-14 items-center justify-between gap-3 border-b bg-card/90 px-4 backdrop-blur-sm">
          <div className="flex items-center gap-2.5">
            <div className="flex size-8 items-center justify-center rounded-lg bg-primary/10 text-primary">
              <LayersIcon className="size-4" />
            </div>
            <span className="text-sm font-semibold tracking-tight">
              GlareOff
            </span>
          </div>

          <TabsList>
            <TabsTrigger value="single">Đơn ảnh</TabsTrigger>
            <TabsTrigger value="compare">So sánh 5x</TabsTrigger>
            <TabsTrigger value="benchmark">Thực nghiệm</TabsTrigger>
          </TabsList>

          <div className="flex items-center gap-2">
            <Badge variant="outline" className="hidden font-mono sm:inline-flex">
              <span
                className={
                  health?.device === "cuda"
                    ? "size-1.5 rounded-full bg-primary"
                    : "size-1.5 rounded-full bg-muted-foreground"
                }
              />
              {gpuShort}
            </Badge>

            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    aria-label="Đổi giao diện sáng tối"
                    onClick={() => setTheme(isDark ? "light" : "dark")}
                  />
                }
              >
                {isDark ? <SunIcon /> : <MoonIcon />}
              </TooltipTrigger>
              <TooltipContent>Giao diện {isDark ? "sáng" : "tối"}</TooltipContent>
            </Tooltip>
          </div>
        </header>

        <TabsContent value="single" className="mt-0">
          <SingleStudio
            examples={examples}
            source={sharedSource}
            onSourceChange={setSharedSource}
          />
        </TabsContent>

        <TabsContent value="compare" className="mt-0">
          <CompareStudio
            examples={examples}
            source={sharedSource}
            onSourceChange={setSharedSource}
          />
        </TabsContent>

        <TabsContent value="benchmark" className="mt-0">
          <BenchmarkView />
        </TabsContent>
      </Tabs>
    </TooltipProvider>
  )
}

export default App
