export type MethodKey =
  | "adaptive"
  | "rdnet"
  | "dsit"
  | "dsrnet"
  | "relative_smoothness"
  | "gensirr"

export type BackboneKey = "rdnet" | "dsit" | "dsrnet"
export type TtaMode = "none" | "hflip" | "dihedral4"
export type GenSirrBackend = "hf_space" | "local_quantized"
export type GenSirrQuant = "int4" | "fp8"

export interface GenSirrStatus {
  hf_token_configured: boolean
  hf_token_masked: string | null
  hf_space_repo: string
  local_deps_installed: boolean
  local_ckpt_path: string
  local_ckpt_exists: boolean
  local_configs_ready: boolean
  local_embeds_ready: boolean
  local_ready: boolean
  estimated_download_gb: number
  download_command: string
}

export interface HealthInfo {
  status: string
  device: string
  gpu_name: string
  loaded_models: string[]
}

export interface ExampleItem {
  id: string
  label: string
  dataset: string
  thumb_url: string
  image_url: string
}

export interface SelectedImageSource {
  kind: "file" | "example"
  file?: File
  example?: ExampleItem
  previewUrl: string
  label: string
}

export interface SeparateResponse {
  width: number
  height: number
  method: MethodKey
  method_label: string
  method_tag: string
  hardware: string
  elapsed_ms: number
  tiled: boolean
  passes?: number
  mask_mean: number | null
  reflection_mean: number
  input_url: string
  t_url: string
  r_url: string
  mask_url: string | null
}

export interface CompareMethodResult {
  key: MethodKey
  label: string
  tag: string
  device: string
  elapsed_ms: number
  t_url: string
  r_url: string
}

export interface CompareResponse {
  width: number
  height: number
  input_url: string
  results: CompareMethodResult[]
}

export interface BenchmarkRow {
  dataset: string
  method: string
  device: string
  num_images: number
  psnr: number
  ssim: number
  lpips: number
  time_ms: number
}

export interface AblationRow {
  variant: string
  num_images: number
  psnr: number
  ssim: number
  lpips: number
  time_ms: number
}

export interface BenchmarkData {
  overall: BenchmarkRow[]
  by_dataset: BenchmarkRow[]
  ablation: AblationRow[]
}
