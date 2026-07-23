import { Minus, Plus } from "lucide-react";

interface NumberStepperProps {
  id: string;
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
}

/** A bordered number input with increment/decrement buttons, clamped to [min, max]. */
export function NumberStepper({ id, value, onChange, min, max }: NumberStepperProps) {
  const clamp = (n: number) => Math.min(max, Math.max(min, n));
  return (
    <div className="stepper-input">
      <button
        type="button"
        aria-label="Decrease"
        disabled={value <= min}
        onClick={() => onChange(clamp(value - 1))}
      >
        <Minus size={13} />
      </button>
      <input
        id={id}
        type="number"
        min={min}
        max={max}
        value={value}
        onChange={(e) => onChange(clamp(Number(e.target.value) || min))}
      />
      <button
        type="button"
        aria-label="Increase"
        disabled={value >= max}
        onClick={() => onChange(clamp(value + 1))}
      >
        <Plus size={13} />
      </button>
    </div>
  );
}
