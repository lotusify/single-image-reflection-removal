const IMAGE_NAME_RE = /\.(png|jpe?g|webp|bmp|gif)$/i

export function normalizePastedFile(raw: File): File {
  const hasMeaningfulName =
    Boolean(raw.name) && raw.name !== "image.png" && raw.name !== "image.jpg"
  if (hasMeaningfulName && raw.type.startsWith("image/")) {
    return raw
  }
  const ext =
    raw.type.startsWith("image/")
      ? raw.type.split("/")[1]?.replace("jpeg", "jpg") || "png"
      : "png"
  const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "")
  const name = hasMeaningfulName ? raw.name : `clipboard-${stamp}.${ext}`
  return new File([raw], name, { type: raw.type || "image/png" })
}

export function extractClipboardEventImage(
  data: DataTransfer | null
): File | null {
  if (!data) return null

  for (const item of Array.from(data.items ?? [])) {
    if (item.kind === "file") {
      const file = item.getAsFile()
      if (
        file &&
        (file.type.startsWith("image/") || IMAGE_NAME_RE.test(file.name))
      ) {
        return normalizePastedFile(file)
      }
    }
  }

  for (const file of Array.from(data.files ?? [])) {
    if (file.type.startsWith("image/") || IMAGE_NAME_RE.test(file.name)) {
      return normalizePastedFile(file)
    }
  }

  return null
}

async function readBrowserClipboardImage(): Promise<File | null> {
  if (
    typeof navigator === "undefined" ||
    !navigator.clipboard ||
    typeof navigator.clipboard.read !== "function"
  ) {
    return null
  }
  try {
    const items = await navigator.clipboard.read()
    for (const item of items) {
      const imageType = item.types.find((t) => t.startsWith("image/"))
      if (imageType) {
        const blob = await item.getType(imageType)
        const ext = imageType.split("/")[1]?.replace("jpeg", "jpg") || "png"
        const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "")
        return new File([blob], `clipboard-${stamp}.${ext}`, {
          type: imageType,
        })
      }
    }
  } catch {
    return null
  }
  return null
}

async function readServerClipboardImage(): Promise<File | null> {
  try {
    const resp = await fetch("/api/clipboard-image", { method: "POST" })
    if (!resp.ok) return null
    const blob = await resp.blob()
    if (!blob.size) return null
    const rawHeader = resp.headers.get("X-Clipboard-Filename")
    const stamp = new Date().toTimeString().slice(0, 8).replace(/:/g, "")
    const filename = rawHeader
      ? decodeURIComponent(rawHeader)
      : `clipboard-${stamp}.png`
    return new File([blob], filename, { type: blob.type || "image/png" })
  } catch {
    return null
  }
}

export async function readImageFromClipboard(): Promise<File | null> {
  const fromBrowser = await readBrowserClipboardImage()
  if (fromBrowser) return fromBrowser
  return readServerClipboardImage()
}
