import { CheckCircle2, Clock, Loader2, XCircle, type LucideIcon } from "lucide-react";

interface StatusMeta {
  label: string;
  icon: LucideIcon;
  tone: "neutral" | "info" | "success" | "danger";
  spin?: boolean;
}

const STATUS_MAP: Record<string, StatusMeta> = {
  uploaded: { label: "Uploaded", icon: Clock, tone: "neutral" },
  processing: { label: "Processing", icon: Loader2, tone: "info", spin: true },
  completed: { label: "Completed", icon: CheckCircle2, tone: "success" },
  failed: { label: "Failed", icon: XCircle, tone: "danger" },
};

export function DocumentStatusBadge({ status }: { status: string }) {
  const meta = STATUS_MAP[status] ?? { label: status, icon: Clock, tone: "neutral" as const };
  const Icon = meta.icon;
  return (
    <span className={`pill pill-${meta.tone}`}>
      <Icon size={11} className={meta.spin ? "spin" : undefined} />
      {meta.label}
    </span>
  );
}
