import { AlertTriangle, Info, XCircle } from "lucide-react";
import type { ReactNode } from "react";

type AlertTone = "danger" | "warning" | "info";

const ICONS: Record<AlertTone, typeof Info> = {
  danger: XCircle,
  warning: AlertTriangle,
  info: Info,
};

interface AlertBannerProps {
  tone: AlertTone;
  children: ReactNode;
}

/** An inline callout for errors, warnings, and informational notices. */
export function AlertBanner({ tone, children }: AlertBannerProps) {
  const Icon = ICONS[tone];
  return (
    <div className={`alert-banner ${tone}`} role={tone === "danger" ? "alert" : "status"}>
      <Icon size={16} strokeWidth={2} />
      <p>{children}</p>
    </div>
  );
}
