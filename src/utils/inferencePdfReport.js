/**
 * Pure-JS PDF 1.4 generator for live FPGA inference reports (N / D1 / T1 scope).
 * Includes colored header banner, status badge, class probability bars, and diagnostic notes.
 */

const VALID_CLASSES = new Set(['N', 'D1', 'T1']);

const CLASS_INFO = {
  N: 'Normal (N): No fault gas; all dissolved gas concentrations are within normal limits.',
  D1: 'Low-Energy Discharge (D1): Dominated by H2 and C2H2.',
  T1: 'Thermal Fault < 700 C (T1): Dominated by CH4 and C2H4 with very low C2H2.',
};

function sanitizePdfText(text) {
  return String(text ?? '')
    .replace(/[^\x20-\x7E]/g, ' ')
    .replace(/\\/g, '\\\\')
    .replace(/\(/g, '\\(')
    .replace(/\)/g, '\\)');
}

function wrapText(text, maxChars = 82) {
  const words = String(text ?? '').split(/\s+/).filter(Boolean);
  const lines = [];
  let current = '';
  for (const word of words) {
    if (!current) {
      current = word;
    } else if (current.length + 1 + word.length <= maxChars) {
      current += ` ${word}`;
    } else {
      lines.push(current);
      current = word;
    }
  }
  if (current) lines.push(current);
  return lines.length ? lines : [''];
}

function buildMismatchExplanation(expected, predicted, confidence, predictedGas) {
  const reasons = [];

  if (expected === predicted) {
    reasons.push(
      `The FPGA prediction (${predicted}) matches the expected label (${expected}) from Data Acquisition.`
    );
    if (CLASS_INFO[predicted]) reasons.push(CLASS_INFO[predicted]);
    if (predictedGas) reasons.push(`Dominant detected gas: ${predictedGas}.`);
    return reasons;
  }

  reasons.push(
    `Mismatch detected: Data Acquisition expected "${expected}", but FPGA predicted "${predicted}"${
      predictedGas ? ` (dominant gas: ${predictedGas})` : ''
    }.`
  );

  if (expected === 'N' && (predicted === 'D1' || predicted === 'T1')) {
    reasons.push(
      'Possible causes: (1) Baseline drift or incomplete chamber purge leaving residual gas, (2) chamber temperature fluctuation shifting MOS sensor resistance, or (3) sensor noise crossing the fault decision boundary.'
    );
  } else if ((expected === 'D1' || expected === 'T1') && predicted === 'N') {
    reasons.push(
      'Possible causes: (1) Gas concentration too low or injection duration too short to separate from baseline, (2) sensor recovery lag, or (3) weak sensor response staying near baseline.'
    );
  } else if (
    (expected === 'D1' && predicted === 'T1') ||
    (expected === 'T1' && predicted === 'D1')
  ) {
    reasons.push(
      'Possible causes: (1) MOS sensor cross-sensitivity between discharge gases (H2/C2H2 for D1) and thermal gases (CH4/C2H4 for T1), (2) overlapping feature magnitudes at low/mid PWM or temperature, or (3) boundary uncertainty between D1 and T1.'
    );
  } else {
    reasons.push(
      'Possible causes: Feature distribution shift, sensor cross-sensitivity, or chamber condition differences between training and live acquisition.'
    );
  }

  if (typeof confidence === 'number' && confidence < 60) {
    reasons.push(
      `Low model confidence (${confidence.toFixed(1)}% < 60%) indicates the sample lies near a class boundary.`
    );
  }

  return reasons;
}

function pdfText(ops, x, y, text, { bold = false, size = 10, color = [0.12, 0.16, 0.23] } = {}) {
  ops.push(`${color[0]} ${color[1]} ${color[2]} rg`);
  ops.push(`BT ${bold ? '/F2' : '/F1'} ${size} Tf 1 0 0 1 ${x} ${y} Tm (${sanitizePdfText(text)}) Tj ET`);
}

function pdfRect(ops, x, y, w, h, { fill, stroke } = {}) {
  if (fill) {
    ops.push(`${fill[0]} ${fill[1]} ${fill[2]} rg`);
  }
  if (stroke) {
    ops.push(`${stroke[0]} ${stroke[1]} ${stroke[2]} RG 0.8 w`);
  }
  ops.push(`${x} ${y} ${w} ${h} re ${fill && stroke ? 'B' : fill ? 'f' : 'S'}`);
}

function buildStyledPdfBytes({
  nowStr,
  modelStr,
  modeStr,
  cycleStr,
  samplesStr,
  latencyStr,
  expected,
  predicted,
  confidenceStr,
  predictedGas,
  isCorrect,
  classProbs,
  gasConfidences,
  explanationParagraphs,
}) {
  const ops = [];

  // Header Banner
  pdfRect(ops, 0, 722, 612, 70, { fill: [0.12, 0.25, 0.69] });
  pdfText(ops, 42, 758, 'FPGA Live Inference Report', { bold: true, size: 17, color: [1, 1, 1] });
  pdfText(ops, 42, 738, `IEC 60599 Fault Diagnosis (N / D1 / T1)  |  Generated: ${nowStr}`, {
    size: 9,
    color: [0.85, 0.91, 1],
  });

  // Status Badge
  const badgeFill = isCorrect ? [0.06, 0.72, 0.51] : [0.94, 0.27, 0.27];
  pdfRect(ops, 445, 742, 125, 24, { fill: badgeFill });
  pdfText(ops, isCorrect ? 479 : 469, 750, isCorrect ? 'CORRECT' : 'MISMATCH', {
    bold: true,
    size: 11,
    color: [1, 1, 1],
  });

  // Section 1: Metadata Box
  let y = 700;
  pdfRect(ops, 42, y - 48, 528, 48, { fill: [0.97, 0.98, 1], stroke: [0.82, 0.87, 0.95] });
  pdfText(ops, 54, y - 18, '1. Inference Metadata', { bold: true, size: 11, color: [0.12, 0.25, 0.69] });
  pdfText(ops, 54, y - 35, `Model: ${modelStr}   |   Mode: ${modeStr}   |   Cycle: ${cycleStr}   |   Samples: ${samplesStr}   |   Latency: ${latencyStr}`, {
    size: 9.5,
  });

  // Section 2: Prediction Comparison
  y -= 64;
  pdfRect(ops, 42, y - 72, 528, 72, { fill: [1, 1, 1], stroke: [0.82, 0.87, 0.95] });
  pdfText(ops, 54, y - 18, '2. Prediction Comparison', { bold: true, size: 11, color: [0.12, 0.25, 0.69] });
  pdfText(ops, 54, y - 36, `Expected Label (Data Acquisition):  ${expected}`, { bold: true, size: 10 });
  pdfText(ops, 300, y - 36, `Predicted Label (FPGA):  ${predicted} (${confidenceStr})`, { bold: true, size: 10 });
  pdfText(ops, 54, y - 54, `Dominant Gas:  ${predictedGas || 'N/A'}`, { size: 10 });
  pdfText(ops, 300, y - 54, `Status:  ${isCorrect ? 'CORRECT' : 'INCORRECT (MISMATCH)'}`, {
    bold: true,
    size: 10,
    color: isCorrect ? [0.04, 0.52, 0.35] : [0.8, 0.15, 0.15],
  });

  // Section 3: Class Probabilities (N, D1, T1)
  y -= 88;
  pdfText(ops, 42, y, '3. Class Probabilities (IEC 60599)', { bold: true, size: 11, color: [0.12, 0.25, 0.69] });
  y -= 18;
  const classes = ['N', 'D1', 'T1'];
  for (const cls of classes) {
    const pct = Number(classProbs?.[cls] ?? 0);
    const barW = Math.max(0, Math.min(100, pct)) * 3.4;
    pdfText(ops, 48, y, `${cls}`, { bold: true, size: 9.5 });
    pdfRect(ops, 82, y - 2, 340, 10, { fill: [0.92, 0.94, 0.97] });
    if (barW > 0) {
      pdfRect(ops, 82, y - 2, barW, 10, { fill: cls === predicted ? [0.15, 0.39, 0.92] : [0.58, 0.64, 0.72] });
    }
    pdfText(ops, 432, y, `${pct.toFixed(1)}%`, { bold: cls === predicted, size: 9.5 });
    y -= 18;
  }

  // Section 4: Gas Confidence Mapping
  if (gasConfidences && typeof gasConfidences === 'object') {
    y -= 6;
    pdfText(ops, 42, y, '4. Gas Confidence Mapping (Derived from Class Probabilities)', {
      bold: true,
      size: 11,
      color: [0.12, 0.25, 0.69],
    });
    y -= 16;
    const entries = Object.entries(gasConfidences)
      .map(([k, v]) => `${k}: ${typeof v === 'number' ? v.toFixed(1) : v}%`)
      .join('   |   ');
    pdfText(ops, 48, y, entries, { size: 9.5 });
    y -= 14;
  }

  // Section 5: Diagnostic Explanation
  y -= 10;
  pdfText(
    ops,
    42,
    y,
    isCorrect ? '5. Diagnostic Summary' : '5. Why This Prediction Could Be Wrong',
    { bold: true, size: 11, color: [0.12, 0.25, 0.69] }
  );
  y -= 16;
  for (const para of explanationParagraphs) {
    for (const line of wrapText(para, 86)) {
      if (y < 45) break;
      pdfText(ops, 48, y, line, { size: 9.5 });
      y -= 13;
    }
    y -= 3;
  }

  const stream = ops.join('\n');
  const objects = [
    '1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n',
    '2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n',
    '3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>\nendobj\n',
    `4 0 obj\n<< /Length ${stream.length} >>\nstream\n${stream}\nendstream\nendobj\n`,
    '5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n',
    '6 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n',
  ];

  let pdf = '%PDF-1.4\n';
  const offsets = [0];
  for (const obj of objects) {
    offsets.push(pdf.length);
    pdf += obj;
  }
  const xrefOffset = pdf.length;
  pdf += `xref\n0 ${objects.length + 1}\n`;
  pdf += '0000000000 65535 f \n';
  for (let i = 1; i < offsets.length; i++) {
    pdf += `${String(offsets[i]).padStart(10, '0')} 00000 n \n`;
  }
  pdf += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF`;
  return new TextEncoder().encode(pdf);
}

export function downloadInferencePdfReport(result, { expectedLabel, modelName } = {}) {
  if (!result || !result.ok) return;

  const predicted = String(result.predicted_fault || '').toUpperCase();
  const expected = String(expectedLabel || 'N').toUpperCase();

  if (!VALID_CLASSES.has(predicted) && !VALID_CLASSES.has(expected)) {
    return;
  }

  const now = new Date();
  const timestamp = now.toISOString().replace(/[:.]/g, '-');
  const isCorrect = expected === predicted;
  const confidenceVal =
    typeof result.confidence === 'number' ? result.confidence : Number(result.confidence);
  const confidenceStr = Number.isFinite(confidenceVal) ? `${confidenceVal.toFixed(1)}%` : 'N/A';
  const latencyStr =
    typeof result.latency_ms === 'number' ? `${result.latency_ms.toFixed(2)} ms` : 'N/A';
  const modeStr =
    result.mode === 'hw' ? 'FPGA Hardware (KV260 PL)' : `Software Fallback (${result.mode || 'cpu'})`;

  const explanationParagraphs = buildMismatchExplanation(
    expected,
    predicted,
    Number.isFinite(confidenceVal) ? confidenceVal : null,
    result.predicted_gas
  );

  const pdfBytes = buildStyledPdfBytes({
    nowStr: now.toLocaleString(),
    modelStr: modelName || result.model_used || 'SNN',
    modeStr,
    cycleStr: String(result.cycle ?? 'Live'),
    samplesStr: String(result.cycle_sample_count ?? result.sample_count ?? 'N/A'),
    latencyStr,
    expected,
    predicted,
    confidenceStr,
    predictedGas: result.predicted_gas,
    isCorrect,
    classProbs: result.class_probabilities,
    gasConfidences: result.gas_confidences,
    explanationParagraphs,
  });

  const blob = new Blob([pdfBytes], { type: 'application/pdf' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `fpga_inference_${expected}_vs_${predicted}_${timestamp}.pdf`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
