Adapters from the team repo (github.com/shivanibhinge/DCSC_Project, shared_adapters/), all PEFT LoRA
rank 16, alpha 32, targets q_proj + v_proj, fp32, base Qwen/Qwen2.5-1.5B-Instruct.

| Served name | Source dir | Training |
|---|---|---|
| customer_support | customer_support_lora | Bitext customer support, 10 optimizer steps |
| text_to_sql | text_to_sql_lora | b-mc2/sql-create-context, 10 optimizer steps |
| test_adapter | test_adapter | not fine-tuned (template for the random adapters) |
