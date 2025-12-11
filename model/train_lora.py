from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

MODEL_NAME = "tiiuae/falcon-rw-1b"
DATASET_PATH = "./data/training/terraform_dataset.json"

print("📌 Cargando dataset...")
dataset = load_dataset("json", data_files=DATASET_PATH)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

def format_dataset(example):
    example["input_text"] = f"Instruction: {example['instruction']}\nResponse:"
    example["labels"] = example["output"]
    return example

dataset = dataset.map(format_dataset)

def tokenize(example):
    return tokenizer(
        example["input_text"],
        truncation=True,
        padding="max_length",
        max_length=512
    )

dataset = dataset.map(tokenize)

lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.1,
    target_modules=["query_key_value"],
)

model = get_peft_model(model, lora_config)

training_args = TrainingArguments(
    output_dir="./model/fine_tuned_model",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    logging_steps=50,
    save_total_limit=2,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"]
)

print("🚀 Entrenando modelo...")
trainer.train()

model.save_pretrained("./model/fine_tuned_model")
tokenizer.save_pretrained("./model/fine_tuned_model")

print("🎉 Modelo entrenado y guardado.")
