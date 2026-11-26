import type { LucideIcon, LucideProps } from "lucide-react"
import {
  Beaker,
  FlaskConical,
  FolderKanban,
  GitCompare,
  Menu,
  MessageSquare,
  Moon,
  Package,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Settings,
  Sun,
} from "lucide-react"

export type IconProps = {
  icon: LucideIcon
  size?: number
  className?: string
  strokeWidth?: number
  "aria-hidden"?: boolean | "true" | "false"
  title?: string
}


export function Icon({
  icon: Lucide,
  size = 16,
  className,
  strokeWidth = 1.75,
  "aria-hidden": ariaHidden = true,
  title,
}: IconProps) {
  const props: LucideProps = {
    size,
    strokeWidth,
    className: className ? `arc-icon ${className}` : "arc-icon",
    "aria-hidden": ariaHidden === false || ariaHidden === "false" ? false : true,
  }
  if (title) props["aria-label"] = title
  return <Lucide {...props} />
}


export function ArcMark({ size = 28 }: { size?: number }) {
  return (
    <svg
      className="arc-mark"
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <rect x="1.5" y="1.5" width="29" height="29" rx="8" className="arc-mark-plate" />
      <path
        className="arc-mark-arc"
        d="M9 21.5C9 15.7 13.7 11 19.5 11"
        strokeWidth="2"
        strokeLinecap="round"
      />
      <circle className="arc-mark-dot" cx="21.5" cy="11" r="1.75" />
    </svg>
  )
}

export const NavIcons = {
  workspaces: FolderKanban,
  chat: MessageSquare,
  lab: Beaker,
  experiments: FlaskConical,
  artifacts: Package,
  compare: GitCompare,
  settings: Settings,
  sun: Sun,
  moon: Moon,
  plus: Plus,
  menu: Menu,
  panelClose: PanelLeftClose,
  panelOpen: PanelLeftOpen,
} as const
