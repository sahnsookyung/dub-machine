export type Language = "ko" | "en" | "ja";

export interface Project {
  id: string;
  name: string;
  source_language: Language;
  target_language: Language;
  created_at: string;
}

export interface MediaAsset {
  id: string;
  project_id: string;
  dialogue_source: string;
  original_path: string;
  channel_paths: string[];
  probe: {
    duration_ms: number;
    channels: number;
    channel_layout: string | null;
    video_frame_rate: string | null;
  };
}

export interface Segment {
  id: string;
  project_id: string;
  media_id: string | null;
  start_ms: number;
  end_ms: number;
  source_language: Language;
  target_language: Language;
  source_speaker_id: string;
  target_actor_id: string | null;
  source_text: string;
  target_text: string;
  translation_brief: {
    relationship: string;
    register: string;
    lip_constraints: string;
    forbidden_terms: string[];
    proper_nouns: string[];
  };
  target_emphasis_words: string[];
  dialogue_pan: number;
  target_duration_ms: number;
  selected_actor_reference_id: string | null;
  selected_render_id: string | null;
  revision: number;
}

export interface Actor {
  id: string;
  name: string;
  consent: {
    granted: boolean;
    granted_by: string;
    granted_at: string;
    permitted_uses: string[];
    expires_at: string | null;
    evidence_uri: string | null;
  };
  active_consent_grant_id: string | null;
}

export interface ActorReference {
  id: string;
  actor_id: string;
  clip_id: string;
  language: Language;
  style: string[];
  duration_ms: number;
  intensity: number;
  speech_rate: number;
  snr_estimate_db: number;
}

export interface RenderAttempt {
  id: string;
  segment_id: string;
  segment_revision: number;
  route: string;
  requested_route: string | null;
  resolved_route: string | null;
  seed: number;
  translation_candidate: {
    text: string;
    meaning_risk: string;
    estimated_duration_ms: number;
  };
  final_duration_ms: number;
  watermark_present: boolean;
  output_sha256: string | null;
  artifact_ids: string[];
  stage_run_ids: string[];
  consent_grant_id: string | null;
  timing_intervention: string | null;
  qa_passed: boolean | null;
  created_at: string;
  generations: Array<{
    candidate_index: number;
    raw_duration_ms: number | null;
    timing_action: string | null;
    accepted: boolean;
    error: string | null;
  }>;
}

export interface Job {
  id: string;
  kind: string;
  status: string;
  result: Record<string, unknown> | null;
  error: string | null;
  cancel_requested: boolean;
  attempt_count: number;
}

export interface RenderRatings {
  meaning: number | null;
  performance: number | null;
  voice_identity: number | null;
  audio_quality: number | null;
}

export interface TranslationCandidate {
  text: string;
  register: string;
  estimated_duration_ms: number;
  meaning_risk: string;
  emphasis_words: string[];
}

export interface Artifacts {
  transcript: { text: string; average_confidence: number | null } | null;
  performance: {
    relative_f0_st: Array<number | null>;
    relative_energy_db: number[];
    pauses: Array<{ start_ms: number; duration_ms: number }>;
    emphasis: Array<{ word_index: number; strength: number; source_concept: string }>;
    f0_confidence: Array<number | null>;
    speech_mask_confidence: number[];
    extractor_provenance: Record<string, string>;
    delivery_label: string;
    intensity: number;
    speech_rate: number;
    speech_rate_unit: string;
    terminal_contour: string;
  } | null;
  translations: {
    literal_translation: string;
    candidates: TranslationCandidate[];
  } | null;
  translation_bundle?: {
    literal_translation: string;
    candidates: TranslationCandidate[];
    evaluations: Array<{
      candidate_index: number;
      evaluator: string;
      score: number | null;
      hard_failures: string[];
      warnings: string[];
    }>;
    terminology: Array<{
      term: string;
      kind: string;
      severity: string;
      message: string;
    }>;
  } | null;
  alignment?: {
    anchors: Array<{
      text: string;
      start_ms: number;
      end_ms: number;
      unit: string;
      confidence: number | null;
    }>;
  } | null;
  provenance?: Array<{
    id: string;
    kind: string;
    sha256: string;
    producer: string;
  }>;
}

export interface Health {
  status: string;
  model_backend: "demo" | "local";
  capabilities: {
    two_stage: boolean;
    direct_tts: boolean;
    moss_tts: boolean;
    automatic_translation: boolean;
  };
}

export interface RenderQA {
  passed: boolean;
  hard_failures: string[];
  advisories: string[];
  flags: string[];
  semantic: {
    word_error_rate: number;
    character_error_rate: number;
    missing_proper_nouns: string[];
    repeated_phrase: boolean;
    wrong_language: boolean;
    hallucinated_continuation: boolean;
  };
  duration: {
    duration_error_ms: number;
    duration_error_percent: number;
    passes: boolean;
  };
  prosody: {
    f0_correlation: number | null;
    energy_correlation: number | null;
  };
  reference_noise: {
    possible_noise_transfer: boolean;
  };
  speaker_identity: {
    verifier: string;
    target_similarity: number | null;
    source_similarity: number | null;
    severe_source_leakage: boolean;
  };
}

export interface CapabilityReport {
  manifest_schema: number;
  manifest_hash: string;
  offline: boolean;
  resource_limit_gb: number;
  components: Record<
    string,
    {
      repository: string;
      revision: string;
      license: string;
      runtime: string;
      pack_id: string;
      available: boolean;
      license_accepted: boolean;
      requires_acceptance: boolean;
      terms_url: string | null;
      terms_digest: string | null;
      estimated_peak_memory_gb: number | null;
    }
  >;
  routes: Record<
    string,
    {
      experimental: boolean;
      promoted: boolean;
      estimated_peak_memory_gb: number | null;
      resource_admitted: boolean;
      available: boolean;
    }
  >;
  model_packs: Record<
    string,
    {
      title: string;
      description: string;
      components: string[];
      accepted: boolean;
    }
  >;
  promotions: Array<Record<string, unknown>>;
  component_promotions: Array<Record<string, unknown>>;
}

export interface GlossaryEntry {
  id: string;
  source_term: string;
  target_term: string;
  kind: "required" | "proper_noun" | "forbidden";
  notes: string;
}

export interface TranslationMemoryEntry {
  id: string;
  source_text: string;
  target_text: string;
  register: string;
  approved_by: string;
}

export interface AssistedPreview {
  preview: {
    id: string;
    kind: "diarization" | "separation" | "cleanup";
    component_id: string;
    turns: Array<{
      start_ms: number;
      end_ms: number;
      speaker_label: string;
      overlap: boolean;
    }>;
    warnings: string[];
    residual_path: string | null;
  };
  decision: {
    approved: boolean;
    decided_by: string;
    notes: string;
  } | null;
}
