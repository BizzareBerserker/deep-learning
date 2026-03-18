from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer
from dotenv import load_dotenv

import evaluate
import numpy as np
import nltk
import torch
import torch.nn.functional as F

load_dotenv()

model_checkpoint = "t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)

raw_dataset = load_dataset("llamafactory/cnn_dailymail_tiny")
train_split = raw_dataset["train"]
# val_split = raw_dataset["validation"]
test_split = raw_dataset["test"]

max_input_length = 512
max_target_length = 128

nltk.download("punkt")
rouge = evaluate.load("rouge")

def preprocess_function(examples):
    inputs = [inst + input for inst, input in zip(examples["instruction"], examples["input"])]
    model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True)
    
    labels = tokenizer(examples["output"], max_length=max_target_length, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_train = train_split.map(preprocess_function, batched=True)
# tokenized_val = val_split.map(preprocess_function, batched=True)
tokenized_test = test_split.map(preprocess_function, batched=True)

def compute_metrics(pred):
    predictions, labels = pred
    decode_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decode_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    decoded_preds = ["\n".join(nltk.sent_tokenize(pred.strip())) for pred in decode_preds]
    decoded_labels = ["\n".join(nltk.sent_tokenize(label.strip())) for label in decode_labels]
    result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
    result = {key: round(value * 100, 4) for key, value in result.items()}
    return result

if __name__ == "__main__":
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    training_args = Seq2SeqTrainingArguments(
        output_dir="./results",
        # evaluation_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=3,
        predict_with_generate=True,
        fp16=True,
    )
    
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    trainer.train()
    
    # Demo with a sample from the test set
    sample = test_split[0]
    sample_instruction = sample["instruction"]
    sample_text = sample["input"]
    reference_summary = sample["output"]
    
    input_text = sample_instruction + sample_text
    inputs = tokenizer(input_text, return_tensors="pt", max_length=max_input_length, truncation=True).to(model.device)
    
    # get probability distribution of first valid token
    outputs = model.generate(**inputs, 
                             max_length=max_target_length, 
                             early_stopping=True, 
                             output_scores=True,
                             return_dict_in_generate=True)
    
    first_step_logits = outputs.scores[0]
    probabilities = F.softmax(first_step_logits, dim=-1)
    top_10_probs, top_10_indices = torch.topk(probabilities[0], k=10, dim=-1)
    
    # get top 10 tokens and their probabilities
    for i in range(10):
        token_id = top_10_indices[i].item()
        token_prob = top_10_probs[i].item()
        token_str = tokenizer.decode([token_id])
        print(f"Token: {token_str:<10}, Probability: {token_prob:.2%}")

    # generate one sample summary
    generated_ids = outputs.sequences[0]
    generated_summary = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print("Article: ", sample_text)
    print("Generated Summary: ", generated_summary)
    print("Reference Summary: ", reference_summary)
    
    # # Test
    # test_results = trainer.evaluate(tokenized_test)
    # print("ROUGE Score: ", test_results)
