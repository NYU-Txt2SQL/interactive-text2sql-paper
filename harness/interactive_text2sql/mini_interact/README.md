# 🎯 Mini-Interact Dataset

🚀 A portable and easy-to-eval version containing 300 tasks specifically for SQLite, with ambiguity resolution and follow-up query separately and decoupled. **HuggingFace Dataset Card:** [bird-mini-interact](https://huggingface.co/datasets/birdsql/mini-interact).

## 📋 Current Status

The **Mini-Interact** dataset is designed with the following characteristics:

- 🗄️ **Database**: SQLite-based
- 🔍 **Query Scope**: SELECT-only queries (CRUD operations coming soon!)
- 🎯 **Focus**: Cuttently Priority Questions (decoupled from Follow-Up questions)
- 🧠 **Ambiguity Type**: Knowledge-Based (Personalized Ambiguities in development)

## 🚀 Implementation

Mini-Interact retains only the **a-Interact (Agentic Interaction)** implementation:

- [`knowledge_based/mini_interact_agent`](knowledge_based/mini_interact_agent)

See the [agent README](knowledge_based/mini_interact_agent/README.md#setup-and-usage)
for the end-to-end setup, data merge, smoke test, and evaluation commands.

The c-Interact conversational implementation is not included.

---

## 📦 Available Versions

### 1. Knowledge-Based Ambiguity Version 🌐✨
**Status**: ✅ Currently Available

In this version, the system navigates uncertainty and ambiguity stemming from:
- 📚 Incomplete knowledge bases
- ❓ Unclear or underspecified information
- 🔄 Context-dependent interpretations

This release focuses on how AI systems handle ambiguity when knowledge is partial or imprecise.

---

### 2. Personalized Ambiguity Version 💫🧩
**Status**: 🔜 Coming Soon

The upcoming personalized ambiguity version will tackle a different challenge:
- 👤 **User-Specific Preferences**: Adapts to individual user context
- 🧩 **Contextual Adaptation**: Resolves ambiguity based on user history and preferences

---

## 🗺️ Roadmap

| Feature | Status |
|---------|--------|
| 🔍 SELECT Queries | ✅ Released |
| ➕ CRUD Operations | 🔜 Coming Soon |
| 🧠 Knowledge-Based Ambiguities | ✅ Released |
| 💫 Personalized Ambiguities | 🔜 Coming Soon |
| 💬 Follow-Up Questions | 🔜 Coming Soon |

---

## 🤝 Contributing

We welcome contributions! Feel free to:
- 🐛 Report issues
- 💡 Suggest features
- 🔧 Submit pull requests

---

## 📧 Contact

Questions? Reach out to us at [bird.bench25@gmail.com](mailto:bird.bench25@gmail.com)
