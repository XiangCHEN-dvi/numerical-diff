export type Difference = { index: number[]; left: string; right: string };
export type Step = {
  line: number; kind: string; shape: number[]; dtype: string; value: string;
  difference?: Difference & { max_abs_error: number | string; paired_event: number };
};
export type FunctionRanges = { left: { start: number; end: number }; right: { start: number; end: number } };
export type Sample = {
  index: number;
  original_outputs?: {
    left: string; right: string; equivalent: boolean;
    max_abs_error: number | string; max_rel_error: number | string;
    largest_difference?: Difference | null;
  };
  search?: { failed: number; attempted: number; first_failure?: string };
  intervention: {
    side: string; target_line: number; donor_line: number;
    donor_value?: string; donor_dtype?: string; injected_value?: string; injected_dtype?: string;
  } | null;
  alignment: { tag: string; left: Step | null; right: Step | null }[];
};

export type CompareRequest = {
  left_path: string;
  right_path: string;
  function_name: string;
  num_samples: number;
  input_shape: number[];
  rtol: number;
  atol: number;
  seed: number;
  method: string;
  timeout_seconds: number;
  source_sha256?: { left: string; right: string };
};

export type CompareResponse = {
  status: "ok" | "error";
  message?: string;
  result?: {
    equivalent: boolean;
    trace_equivalent: boolean;
    samples_checked: number;
    max_abs_error: number | string;
    max_rel_error: number | string;
    counterexample_sample: number | null;
    trace_divergence_sample: number | null;
    output_max_abs_error?: number | string;
    output_max_rel_error?: number | string;
    trace_steps_left: number;
    trace_steps_right: number;
    samples: Sample[];
    function_ranges: FunctionRanges;
    languages: { left: string; right: string };
  };
};

export type Metrics = Pick<NonNullable<CompareResponse["result"]>,
  "trace_equivalent" | "samples_checked" | "max_abs_error" | "max_rel_error" |
  "output_max_abs_error" | "output_max_rel_error">;
