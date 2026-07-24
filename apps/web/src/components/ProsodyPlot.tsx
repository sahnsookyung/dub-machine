import { useEffect, useRef } from "react";

interface Props {
  pitch: Array<number | null>;
  energy: number[];
}

export function ProsodyPlot({ pitch, energy }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    const context = element.getContext("2d");
    if (!context) return;
    const scale = window.devicePixelRatio || 1;
    const width = element.clientWidth;
    const height = element.clientHeight;
    element.width = width * scale;
    element.height = height * scale;
    context.scale(scale, scale);
    context.clearRect(0, 0, width, height);
    context.strokeStyle = "#343831";
    context.beginPath();
    context.moveTo(0, height / 2);
    context.lineTo(width, height / 2);
    context.stroke();

    drawSeries(context, energy, width, height, "#86a47a", 0.55);
    drawSeries(context, pitch, width, height, "#d9ff56", 1);
  }, [pitch, energy]);
  return <canvas className="prosody-plot" ref={canvas} aria-label="Relative pitch and energy contours" />;
}

function drawSeries(
  context: CanvasRenderingContext2D,
  values: Array<number | null>,
  width: number,
  height: number,
  color: string,
  alpha: number,
) {
  const finite = values.filter((value): value is number => value !== null && Number.isFinite(value));
  if (finite.length < 2) return;
  const limit = Math.max(1, ...finite.map((value) => Math.abs(value)));
  context.strokeStyle = color;
  context.globalAlpha = alpha;
  context.lineWidth = 1.5;
  context.beginPath();
  let open = false;
  values.forEach((value, index) => {
    if (value === null || !Number.isFinite(value)) {
      open = false;
      return;
    }
    const x = (index / Math.max(1, values.length - 1)) * width;
    const y = height / 2 - (value / limit) * height * 0.42;
    if (open) context.lineTo(x, y);
    else context.moveTo(x, y);
    open = true;
  });
  context.stroke();
  context.globalAlpha = 1;
}
