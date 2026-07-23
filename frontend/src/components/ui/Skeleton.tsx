interface SkeletonProps {
  width?: string | number;
  height?: string | number;
  radius?: string;
  className?: string;
}

/** A single shimmering placeholder block. */
export function Skeleton({ width = "100%", height = 13, radius = "6px", className }: SkeletonProps) {
  return (
    <span
      className={`skeleton${className ? ` ${className}` : ""}`}
      style={{ width, height, borderRadius: radius }}
      aria-hidden="true"
    />
  );
}

/** Placeholder row matching the shape of a document list item. */
export function SkeletonDocRow() {
  return (
    <div className="doc" aria-hidden="true">
      <div className="doc-info" style={{ flex: 1 }}>
        <Skeleton width="68%" height={12} />
        <Skeleton width="42%" height={10} className="mt-xs" />
      </div>
      <Skeleton width={70} height={20} radius="999px" />
    </div>
  );
}

/** Placeholder card matching the shape of a search result. */
export function SkeletonResultCard() {
  return (
    <div className="result" aria-hidden="true">
      <div className="top">
        <Skeleton width={64} height={20} radius="999px" />
        <Skeleton width={44} height={20} radius="999px" />
      </div>
      <Skeleton height={12} />
      <Skeleton height={12} width="88%" className="mt-xs" />
      <Skeleton height={12} width="70%" className="mt-xs" />
    </div>
  );
}
