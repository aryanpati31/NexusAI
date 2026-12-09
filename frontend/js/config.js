/**
 * Frontend configuration and module navigation registry.
 */

export const CONFIG = {
  API_BASE_URL: "http://127.0.0.1:8000/api/v1",
  DOCS_URL: "http://127.0.0.1:8000/docs",
  HEALTH_POLL_INTERVAL_MS: 15000,
  REQUEST_TIMEOUT_MS: 4500,
  MAX_UPLOAD_SIZE_MB: 25,
};

export const NAV_SECTIONS = [
  {
    title: "Platform",
    items: [
      {
        id: "overview",
        label: "Overview",
        subtitle: "Centralized architecture and live service telemetry",
        badge: "Live",
        badgeTone: "active",
      },
    ],
  },
  {
    title: "Phase 1 · Foundation",
    items: [
      {
        id: "data-intelligence",
        label: "Data Intelligence",
        subtitle: "Dataset ingestion, automated profiling, and EDA charts",
        badge: "Live",
        badgeTone: "active",
      },
    ],
  },
  {
    title: "AI & ML Roadmap",
    items: [
      {
        id: "machine-learning",
        label: "Machine Learning",
        subtitle: "Phase 2 · Scikit-learn training, evaluation, comparison & inference",
        badge: "Live",
        badgeTone: "active",
      },
      {
        id: "deep-learning",
        label: "Deep Learning",
        subtitle: "Phase 3 · PyTorch neural architectures",
        badge: "P3",
        badgeTone: "planned",
      },
      {
        id: "computer-vision",
        label: "Computer Vision",
        subtitle: "Phase 3 · OpenCV image analysis & detection",
        badge: "P3",
        badgeTone: "planned",
      },
      {
        id: "nlp",
        label: "NLP Studio",
        subtitle: "Phase 3 · Hugging Face Transformers pipelines",
        badge: "P3",
        badgeTone: "planned",
      },
      {
        id: "generative-ai",
        label: "Generative AI",
        subtitle: "Phase 4 · LLM workflows & prompt orchestration",
        badge: "P4",
        badgeTone: "planned",
      },
      {
        id: "rag",
        label: "RAG Knowledge",
        subtitle: "Phase 4 · Qdrant & Sentence Transformers retrieval",
        badge: "P4",
        badgeTone: "planned",
      },
      {
        id: "multi-agent",
        label: "Multi-Agent Systems",
        subtitle: "Phase 5 · LangGraph autonomous orchestration",
        badge: "P5",
        badgeTone: "planned",
      },
      {
        id: "reinforcement-learning",
        label: "Reinforcement Learning",
        subtitle: "Phase 6 · Policy training & simulation metrics",
        badge: "P6",
        badgeTone: "planned",
      },
      {
        id: "mlops",
        label: "Evaluation & MLOps",
        subtitle: "Phase 7 · MLflow tracking & model governance",
        badge: "P7",
        badgeTone: "planned",
      },
    ],
  },
];

export const DEFAULT_MODULES = [
  {
    id: "data-intelligence",
    name: "Data Science & Analytics",
    phase: 1,
    status: "active",
    description: "Dataset ingestion, automated profiling, missingness, and EDA charts.",
  },
  {
    id: "machine-learning",
    name: "Machine Learning Engine",
    phase: 2,
    status: "active",
    description: "Tabular training, evaluation, model comparison, and live inference.",
  },
  {
    id: "deep-learning",
    name: "Deep Learning",
    phase: 3,
    status: "planned",
    description: "PyTorch neural architectures, training telemetry, and inference.",
  },
  {
    id: "computer-vision",
    name: "Computer Vision",
    phase: 3,
    status: "planned",
    description: "OpenCV image pipelines, object detection, and visual diagnostics.",
  },
  {
    id: "nlp",
    name: "Natural Language Processing",
    phase: 3,
    status: "planned",
    description: "Transformers tokenization, classification, NER, and semantic analysis.",
  },
  {
    id: "generative-ai",
    name: "Generative AI",
    phase: 4,
    status: "planned",
    description: "Structured LLM workflows, prompt templates, and streaming responses.",
  },
  {
    id: "rag",
    name: "Retrieval-Augmented Generation",
    phase: 4,
    status: "planned",
    description: "Document chunking, Sentence Transformers embeddings, and Qdrant retrieval.",
  },
  {
    id: "multi-agent",
    name: "Multi-Agent AI Systems",
    phase: 5,
    status: "planned",
    description: "LangGraph stateful orchestration across specialized reasoning agents.",
  },
  {
    id: "reinforcement-learning",
    name: "Reinforcement Learning",
    phase: 6,
    status: "planned",
    description: "Policy simulation, reward curves, and environment evaluation.",
  },
  {
    id: "mlops",
    name: "Model Evaluation & MLOps",
    phase: 7,
    status: "planned",
    description: "MLflow experiment tracking, model registry, and drift monitoring.",
  },
];

