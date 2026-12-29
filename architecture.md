# ChestX-AI Assistant — System Architecture

This document summarizes the architecture described by the [ChestX-AI-Assistant repository](https://github.com/Jaiswal-Akshay/ChestX-AI-Assistant). The diagram reflects the README and visible repository layout; exact runtime interfaces have not been verified from source files.

```mermaid
flowchart TB
  subgraph INPUT["1 · Input"]
    USER["Clinician / User"]
    XRAY["Chest X-ray image"]
    USER --> XRAY
  end

  subgraph APP["2 · Application Pipeline"]
    INGEST["Image ingestion"]
    PREP["Validation & preprocessing"]
    ORCH["Pipeline orchestration"]
    XRAY --> INGEST --> PREP --> ORCH
  end

  subgraph ML["3 · Machine Learning"]
    MODEL["Image classifier<br/>ResNet18 or DenseNet121"]
    SCORES["Multi-label predictions<br/>Atelectasis · Cardiomegaly<br/>Consolidation · Pleural Effusion · Pneumonia"]
    XAI["Grad-CAM explanation<br/>(optional)"]
    ORCH --> MODEL --> SCORES
    MODEL -. optional .-> XAI
  end

  subgraph REPORT["4 · Report Generation"]
    ASSEMBLE["Build report context<br/>predictions + optional explanation"]
    LLM["LLM provider<br/>Groq or OpenAI-compatible API"]
    DRAFT["Radiology-style report"]
    SCORES --> ASSEMBLE
    XAI -. optional .-> ASSEMBLE
    ASSEMBLE --> LLM --> DRAFT
  end

  subgraph OUTPUT["5 · Output"]
    PDF["PDF report"]
    STORE["Generated artifacts<br/>outputs/"]
    DRAFT --> PDF --> STORE
  end

  subgraph REPO["Repository Components"]
    CFG["configs/<br/>model and training settings"]
    DATA["src/data + data/<br/>data loading"]
    TRAIN["src/training + src/train.py<br/>model training"]
    COMMON["src/common<br/>shared utilities"]
    CFG -. configures .-> MODEL
    DATA -. supports .-> PREP
    TRAIN -. produces model .-> MODEL
    COMMON -. shared code .-> ORCH
  end

  classDef user fill:#E8F1FF,stroke:#2563EB,color:#172554,stroke-width:1.5px;
  classDef app fill:#F1F5F9,stroke:#64748B,color:#0F172A;
  classDef ml fill:#E8FAF3,stroke:#059669,color:#064E3B;
  classDef report fill:#FFF7E6,stroke:#D97706,color:#7C2D12;
  classDef output fill:#F5EFFF,stroke:#7C3AED,color:#3B0764;
  classDef repo fill:#F8FAFC,stroke:#94A3B8,color:#334155;

  class USER,XRAY user;
  class INGEST,PREP,ORCH app;
  class MODEL,SCORES,XAI ml;
  class ASSEMBLE,LLM,DRAFT report;
  class PDF,STORE output;
  class CFG,DATA,TRAIN,COMMON repo;
```

## Processing flow

1. Ingest and preprocess a chest X-ray.
2. Run the configured classifier to produce multi-label predictions.
3. Optionally generate a Grad-CAM explanation.
4. Pass the findings to the configured LLM provider for report drafting.
5. Export the report as a PDF under the generated outputs.

## Repository areas

- `configs/` — baseline and model configuration.
- `src/data/`, `src/models/`, `src/training/` — data and model pipeline.
- `src/explainability/` — Grad-CAM functionality.
- `src/reporting/` — report generation and output.
- `src/common/` — shared utilities.
- `outputs/` — generated artifacts.
