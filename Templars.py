"""
🏛️ ULTIMATE LEGAL CONTRACT COMPLIANCE & RISK ANALYSIS SYSTEM
🎯 Colab-Optimized with Advanced GPU Acceleration
⚡ Multi-Task Learning with Explainable AI
🔥 Production-Ready with CUAD Dataset Integration
"""

import os
import sys
import json
import torch
import random
import numpy as np
import pandas as pd
import re
import time
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Core ML/DL
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast

# Transformers
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoConfig,
    get_linear_schedule_with_warmup,
    get_cosine_schedule_with_warmup
)

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

# Metrics
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Fix colorama for Colab
try:
    from colorama import Fore, Style, init
    init(autoreset=True)
except:
    class Fore:
        CYAN = YELLOW = GREEN = RED = BLUE = MAGENTA = WHITE = ""
    class Style:
        RESET_ALL = ""

# ======================
# GPU OPTIMIZATION & CONFIG
# ======================
def setup_gpu():
    """Optimize GPU settings for Colab"""
    if torch.cuda.is_available():
        # Set GPU memory allocation
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Get GPU info
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9

        print(f"✅ GPU Detected: {gpu_name}")
        print(f"✅ GPU Memory: {gpu_memory:.2f} GB")

        # Optimize settings based on GPU
        if 'T4' in gpu_name or 'P100' in gpu_name:
            return {'mixed_precision': True, 'batch_size': 8, 'gradient_checkpointing': True}
        elif 'V100' in gpu_name or 'A100' in gpu_name:
            return {'mixed_precision': True, 'batch_size': 16, 'gradient_checkpointing': False}
        else:
            return {'mixed_precision': True, 'batch_size': 4, 'gradient_checkpointing': True}
    else:
        print("⚠️  No GPU detected, using CPU")
        return {'mixed_precision': False, 'batch_size': 2, 'gradient_checkpointing': False}

# Setup GPU
gpu_config = setup_gpu()

# ======================
# ADVANCED CONFIGURATION
# ======================
class AdvancedConfig:
    """Ultimate configuration with adaptive settings"""

    # GPU Settings
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    USE_AMP = gpu_config['mixed_precision']
    GRADIENT_CHECKPOINTING = gpu_config['gradient_checkpointing']
    BATCH_SIZE = gpu_config['batch_size']
    GRADIENT_ACCUMULATION_STEPS = 4 if gpu_config['batch_size'] < 8 else 2
    NUM_WORKERS = min(4, os.cpu_count() // 2) if torch.cuda.is_available() else 0
    PIN_MEMORY = True if torch.cuda.is_available() else False

    # Model Architecture
    MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
    MAX_LENGTH = 512
    HIDDEN_SIZE = 768

    # Training Hyperparameters
    LEARNING_RATE = 2e-5
    WEIGHT_DECAY = 0.01
    EPOCHS = 15
    WARMUP_RATIO = 0.1
    LABEL_SMOOTHING = 0.1
    DROPOUT_RATE = 0.3

    # Advanced Loss
    FOCAL_LOSS_GAMMA = 2.0
    FOCAL_LOSS_ALPHA = 0.25
    ASYMMETRIC_LOSS_GAMMA_POS = 1.0
    ASYMMETRIC_LOSS_GAMMA_NEG = 4.0

    # Compliance Categories (Realistic for CUAD)
    COMPLIANCE_CATEGORIES = [
        "data_privacy", "intellectual_property", "confidentiality",
        "liability", "indemnification", "termination",
        "jurisdiction", "payment_terms", "insurance",
        "warranty", "other"
    ]

    # Risk Levels
    RISK_LEVELS = ["low", "medium_low", "medium", "medium_high", "high", "critical"]

    # Paths (Colab optimized)
    BASE_PATH = "/content/legal_ai_system"
    DATA_PATH = f"{BASE_PATH}/data"
    MODEL_PATH = f"{BASE_PATH}/models"
    LOG_PATH = f"{BASE_PATH}/logs"
    CACHE_PATH = f"{BASE_PATH}/cache"

    def __init__(self):
        # Create all directories
        for path in [self.DATA_PATH, self.MODEL_PATH, self.LOG_PATH, self.CACHE_PATH]:
            os.makedirs(path, exist_ok=True)

        # Setup device info
        self.device_info = {
            "device": str(self.DEVICE),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "memory_gb": torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
        }

        # Print configuration
        self.print_config()

    def print_config(self):
        """Beautiful configuration printing"""
        print(f"\n{Fore.CYAN}{'='*60}")
        print(f"{Fore.YELLOW}🚀 ADVANCED LEGAL AI SYSTEM CONFIGURATION")
        print(f"{Fore.CYAN}{'='*60}")

        sections = {
            "🎯 GPU Configuration": [
                f"Device: {self.device_info['device']}",
                f"GPU: {self.device_info['gpu_name']}",
                f"Memory: {self.device_info['memory_gb']:.1f} GB",
                f"Mixed Precision: {self.USE_AMP}",
                f"Batch Size: {self.BATCH_SIZE}"
            ],
            "🧠 Model Architecture": [
                f"Model: {self.MODEL_NAME}",
                f"Max Length: {self.MAX_LENGTH}",
                f"Hidden Size: {self.HIDDEN_SIZE}",
            ],
            "⚡ Training Settings": [
                f"Learning Rate: {self.LEARNING_RATE}",
                f"Epochs: {self.EPOCHS}",
                f"Warmup Ratio: {self.WARMUP_RATIO}",
                f"Gradient Accumulation: {self.GRADIENT_ACCUMULATION_STEPS}"
            ],
            "📊 Classification Tasks": [
                f"Compliance Categories: {len(self.COMPLIANCE_CATEGORIES)}",
                f"Risk Levels: {len(self.RISK_LEVELS)}"
            ]
        }

        for section, items in sections.items():
            print(f"\n{Fore.GREEN}{section}")
            for item in items:
                print(f"  {Fore.WHITE}• {item}")

        print(f"\n{Fore.CYAN}{'='*60}\n")

config = AdvancedConfig()

# ======================
# DATA LOADER FOR CUAD
# ======================
class CUADDataLoader:
    """Load and process CUAD dataset"""

    @staticmethod
    def load_cuad_data():
        """Load CUAD dataset from existing file"""
        print(f"{Fore.CYAN}📥 LOADING CUAD DATASET...")

        # Try different possible locations
        cuad_paths = [
            "./CUAD_v1.json",  # Current directory
            "/content/CUAD_v1.json",  # Colab root
            f"{config.DATA_PATH}/CUAD_v1.json",  # Your data path
            "./legal_ai_system/data/CUAD_v1.json",  # Another location
        ]

        cuad_data = None
        loaded_path = None

        for path in cuad_paths:
            if os.path.exists(path):
                try:
                    print(f"  Loading from: {path}")
                    with open(path, 'r') as f:
                        cuad_data = json.load(f)
                    loaded_path = path
                    print(f"{Fore.GREEN}  ✓ CUAD dataset loaded: {len(cuad_data['data'])} contracts")
                    break
                except Exception as e:
                    print(f"  ✗ Error loading {path}: {e}")

        if not cuad_data:
            print(f"{Fore.RED}  ✗ Could not load CUAD dataset")
            return None

        return cuad_data

    @staticmethod
    def process_cuad_contracts(cuad_data, max_contracts=2000):
        """Process CUAD contracts into training format"""
        print(f"{Fore.WHITE}  Processing CUAD contracts...")

        processed_contracts = []

        for contract in tqdm(cuad_data['data'][:max_contracts], desc="Processing"):
            try:
                # Extract text
                text = contract['paragraphs'][0]['context'][:3000]  # Limit length

                # Extract Q&A annotations
                qas = contract.get('paragraphs', [{}])[0].get('qas', [])

                # Create compliance labels based on CUAD categories
                compliance_labels = CUADDataLoader.infer_compliance_labels(text, qas)

                # Calculate risk level based on annotations
                risk_level = CUADDataLoader.infer_risk_level(text, qas)

                processed_contracts.append({
                    'text': text,
                    'compliance_labels': compliance_labels,
                    'risk_level': risk_level,
                    'source': 'cuad',
                    'qas_count': len(qas)
                })
            except Exception as e:
                continue

        print(f"{Fore.GREEN}  ✓ Processed {len(processed_contracts)} contracts")
        return processed_contracts

    @staticmethod
    def infer_compliance_labels(text, qas):
        """Infer compliance labels from CUAD annotations"""
        labels = [0] * len(config.COMPLIANCE_CATEGORIES)
        text_lower = text.lower()

        # Check for key terms in text
        if any(term in text_lower for term in ['data', 'privacy', 'personal information', 'gdpr']):
            labels[config.COMPLIANCE_CATEGORIES.index('data_privacy')] = 1

        if any(term in text_lower for term in ['confidential', 'proprietary', 'non-disclosure']):
            labels[config.COMPLIANCE_CATEGORIES.index('confidentiality')] = 1

        if any(term in text_lower for term in ['liable', 'liability', 'responsibility']):
            labels[config.COMPLIANCE_CATEGORIES.index('liability')] = 1

        if any(term in text_lower for term in ['indemnif', 'hold harmless', 'compensate']):
            labels[config.COMPLIANCE_CATEGORIES.index('indemnification')] = 1

        # Check CUAD Q&A categories
        for qa in qas:
            question = qa.get('question', '').lower()
            if 'terminat' in question:
                labels[config.COMPLIANCE_CATEGORIES.index('termination')] = 1
            if 'jurisdiction' in question or 'governing law' in question:
                labels[config.COMPLIANCE_CATEGORIES.index('jurisdiction')] = 1
            if 'payment' in question or 'fee' in question:
                labels[config.COMPLIANCE_CATEGORIES.index('payment_terms')] = 1
            if 'insurance' in question:
                labels[config.COMPLIANCE_CATEGORIES.index('insurance')] = 1
            if 'warrant' in question:
                labels[config.COMPLIANCE_CATEGORIES.index('warranty')] = 1

        # If no labels, mark as 'other'
        if sum(labels) == 0:
            labels[config.COMPLIANCE_CATEGORIES.index('other')] = 1

        return labels

    @staticmethod
    def infer_risk_level(text, qas):
        """Infer risk level from contract complexity"""
        risk_score = 0

        # Complexity based on Q&A count
        if len(qas) > 15:
            risk_score += 3
        elif len(qas) > 10:
            risk_score += 2
        elif len(qas) > 5:
            risk_score += 1

        # High-risk terms
        text_lower = text.lower()
        high_risk_terms = ['unlimited liability', 'indemnif', 'hold harmless',
                          'confidential', 'penalty', 'termination', 'breach']
        risk_score += sum(1 for term in high_risk_terms if term in text_lower)

        # Convert to risk level
        if risk_score >= 4:
            return config.RISK_LEVELS.index('critical')
        elif risk_score >= 3:
            return config.RISK_LEVELS.index('high')
        elif risk_score >= 2:
            return config.RISK_LEVELS.index('medium_high')
        elif risk_score >= 1:
            return config.RISK_LEVELS.index('medium')
        elif risk_score >= 0.5:
            return config.RISK_LEVELS.index('medium_low')
        else:
            return config.RISK_LEVELS.index('low')

# ======================
# DATASET CLASS
# ======================
class LegalContractDataset(Dataset):
    """Dataset for legal contracts"""

    def __init__(self, contracts, tokenizer, max_length=config.MAX_LENGTH, is_training=True):
        self.contracts = contracts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.is_training = is_training

        print(f"{Fore.CYAN}📊 Dataset initialized: {len(contracts)} contracts")

    def __len__(self):
        return len(self.contracts)

    def __getitem__(self, idx):
        contract = self.contracts[idx]
        text = contract['text']

        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )

        # Prepare labels
        compliance_labels = torch.tensor(contract['compliance_labels'], dtype=torch.float32)
        risk_level = torch.tensor(contract['risk_level'], dtype=torch.long)

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'compliance_labels': compliance_labels,
            'risk_level': risk_level
        }

    def get_sampler(self):
        """Get weighted sampler for imbalanced data"""
        # Simple implementation
        weights = [1.0] * len(self.contracts)
        return WeightedRandomSampler(
            weights=torch.tensor(weights),
            num_samples=len(self.contracts),
            replacement=True
        )

# ======================
# SIMPLIFIED LEGALBERT MODEL
# ======================
class LegalBERTForContractAnalysis(nn.Module):
    """Simplified LegalBERT model for contract analysis"""

    def __init__(self, num_compliance_labels, num_risk_levels):
        super().__init__()

        # Load LegalBERT
        self.legalbert = AutoModel.from_pretrained(config.MODEL_NAME)
        self.hidden_size = self.legalbert.config.hidden_size

        # Dropout
        self.dropout = nn.Dropout(config.DROPOUT_RATE)

        # Compliance classifier
        self.compliance_classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_compliance_labels)
        )

        # Risk classifier
        self.risk_classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_risk_levels)
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights"""
        for module in [self.compliance_classifier, self.risk_classifier]:
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)

    def forward(self, input_ids, attention_mask):
        # Get LegalBERT outputs
        outputs = self.legalbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Pool the outputs
        pooled_output = outputs.pooler_output

        # Apply dropout
        pooled_output = self.dropout(pooled_output)

        # Get predictions
        compliance_logits = self.compliance_classifier(pooled_output)
        risk_logits = self.risk_classifier(pooled_output)

        return {
            'compliance_logits': compliance_logits,
            'risk_logits': risk_logits
        }

# ======================
# SIMPLIFIED LOSS
# ======================
class MultiTaskLoss(nn.Module):
    """Multi-task loss for compliance and risk classification"""

    def __init__(self):
        super().__init__()
        self.compliance_loss = nn.BCEWithLogitsLoss()
        self.risk_loss = nn.CrossEntropyLoss()

    def forward(self, compliance_pred, risk_pred, compliance_true, risk_true):
        loss_compliance = self.compliance_loss(compliance_pred, compliance_true)
        loss_risk = self.risk_loss(risk_pred, risk_true)

        # Weighted combination
        total_loss = 0.6 * loss_compliance + 0.4 * loss_risk

        return {
            'total': total_loss,
            'compliance': loss_compliance,
            'risk': loss_risk
        }

# ======================
# SIMPLIFIED TRAINER
# ======================
class LegalBERTTrainer:
    """Simplified trainer for LegalBERT"""

    def __init__(self, model, train_loader, val_loader, test_loader):
        self.model = model.to(config.DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        # Loss function
        self.criterion = MultiTaskLoss()

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )

        # Scheduler
        total_steps = len(train_loader) * config.EPOCHS // config.GRADIENT_ACCUMULATION_STEPS
        warmup_steps = int(total_steps * config.WARMUP_RATIO)

        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # Mixed precision
        self.scaler = GradScaler(enabled=config.USE_AMP)

        # Training history
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_acc': [], 'val_acc': [],
            'train_f1': [], 'val_f1': []
        }

        # Early stopping
        self.best_val_f1 = 0
        self.patience = 5
        self.patience_counter = 0

    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        risk_preds, risk_labels = [], []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}")

        for step, batch in enumerate(pbar):
            # Move to device
            input_ids = batch['input_ids'].to(config.DEVICE, non_blocking=True)
            attention_mask = batch['attention_mask'].to(config.DEVICE, non_blocking=True)
            compliance_true = batch['compliance_labels'].to(config.DEVICE, non_blocking=True)
            risk_true = batch['risk_level'].to(config.DEVICE, non_blocking=True)

            # Mixed precision forward pass
            with autocast(enabled=config.USE_AMP):
                outputs = self.model(input_ids, attention_mask)
                losses = self.criterion(
                    outputs['compliance_logits'],
                    outputs['risk_logits'],
                    compliance_true,
                    risk_true
                )
                loss = losses['total'] / config.GRADIENT_ACCUMULATION_STEPS

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient accumulation
            if (step + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                self.optimizer.zero_grad()

            # Update metrics
            total_loss += losses['total'].item()

            # Collect predictions
            with torch.no_grad():
                risk_pred = torch.argmax(outputs['risk_logits'], dim=1)
                risk_preds.extend(risk_pred.cpu().numpy())
                risk_labels.extend(risk_true.cpu().numpy())

            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss / (step + 1),
                'lr': self.scheduler.get_last_lr()[0]
            })

        # Calculate epoch metrics
        epoch_loss = total_loss / len(self.train_loader)
        risk_accuracy = accuracy_score(risk_labels, risk_preds)

        return epoch_loss, risk_accuracy

    def evaluate(self, dataloader):
        """Evaluate model"""
        self.model.eval()
        total_loss = 0
        risk_preds, risk_labels = [], []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(config.DEVICE)
                attention_mask = batch['attention_mask'].to(config.DEVICE)
                compliance_true = batch['compliance_labels'].to(config.DEVICE)
                risk_true = batch['risk_level'].to(config.DEVICE)

                outputs = self.model(input_ids, attention_mask)
                losses = self.criterion(
                    outputs['compliance_logits'],
                    outputs['risk_logits'],
                    compliance_true,
                    risk_true
                )

                total_loss += losses['total'].item()

                # Get predictions
                risk_pred = torch.argmax(outputs['risk_logits'], dim=1)
                risk_preds.extend(risk_pred.cpu().numpy())
                risk_labels.extend(risk_true.cpu().numpy())

        # Calculate metrics
        avg_loss = total_loss / len(dataloader)
        risk_accuracy = accuracy_score(risk_labels, risk_preds)
        risk_precision, risk_recall, risk_f1, _ = precision_recall_fscore_support(
            risk_labels, risk_preds, average='weighted'
        )

        return {
            'loss': avg_loss,
            'accuracy': risk_accuracy,
            'f1': risk_f1,
            'precision': risk_precision,
            'recall': risk_recall
        }

    def train(self):
        """Complete training loop"""
        print(f"{Fore.CYAN}{'='*60}")
        print(f"{Fore.YELLOW}🚀 TRAINING LEGALBERT MODEL")
        print(f"{Fore.CYAN}{'='*60}")

        for epoch in range(config.EPOCHS):
            print(f"\n{Fore.GREEN}══════════════════════════════════════════════════════════")
            print(f"{Fore.YELLOW}Epoch {epoch+1}/{config.EPOCHS}")
            print(f"{Fore.GREEN}══════════════════════════════════════════════════════════")

            # Training
            train_loss, train_acc = self.train_epoch(epoch)

            # Validation
            val_metrics = self.evaluate(self.val_loader)

            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_metrics['accuracy'])
            self.history['val_f1'].append(val_metrics['f1'])

            # Print metrics
            print(f"\n{Fore.CYAN}📊 Epoch {epoch+1} Results:")
            print(f"{Fore.WHITE}  Training:")
            print(f"    Loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
            print(f"{Fore.WHITE}  Validation:")
            print(f"    Loss: {val_metrics['loss']:.4f}")
            print(f"    Accuracy: {val_metrics['accuracy']:.4f}")
            print(f"    F1 Score: {val_metrics['f1']:.4f}")

            # Save best model
            if val_metrics['f1'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['f1']
                self.save_model('best_model')
                self.patience_counter = 0
                print(f"\n{Fore.GREEN}✅ New best model saved! (F1: {self.best_val_f1:.4f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"\n{Fore.YELLOW}⚠️  Early stopping triggered at epoch {epoch+1}")
                    break

        # Final evaluation
        print(f"\n{Fore.CYAN}{'='*60}")
        print(f"{Fore.YELLOW}🧪 FINAL TEST EVALUATION")
        print(f"{Fore.CYAN}{'='*60}")

        self.load_model('best_model')
        test_metrics = self.evaluate(self.test_loader)

        print(f"\n{Fore.GREEN}📈 Test Results:")
        print(f"  Loss: {test_metrics['loss']:.4f}")
        print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  F1 Score: {test_metrics['f1']:.4f}")
        print(f"  Precision: {test_metrics['precision']:.4f}")
        print(f"  Recall: {test_metrics['recall']:.4f}")

        # Plot training history
        self.plot_training_history()

        return test_metrics

    def save_model(self, name):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'config': config.__dict__
        }

        path = os.path.join(config.MODEL_PATH, f"{name}.pt")
        torch.save(checkpoint, path)
        print(f"{Fore.GREEN}✓ Model saved: {path}")

    def load_model(self, name):
        """Load model checkpoint"""
        path = os.path.join(config.MODEL_PATH, f"{name}.pt")
        checkpoint = torch.load(path, map_location=config.DEVICE)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']

        print(f"{Fore.GREEN}✓ Model loaded: {path}")

    def plot_training_history(self):
        """Plot training metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss', color='blue')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss', color='orange')
        axes[0, 0].set_title('Training & Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Accuracy
        axes[0, 1].plot(self.history['train_acc'], label='Train Acc', color='green')
        axes[0, 1].plot(self.history['val_acc'], label='Val Acc', color='red')
        axes[0, 1].set_title('Risk Classification Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # F1 Score
        axes[1, 0].plot(self.history['val_f1'], label='Val F1', color='purple')
        axes[1, 0].axhline(y=self.best_val_f1, color='red', linestyle='--', label=f'Best F1: {self.best_val_f1:.3f}')
        axes[1, 0].set_title('Validation F1 Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Combined
        axes[1, 1].plot(self.history['train_loss'], label='Train Loss', alpha=0.7)
        axes[1, 1].plot(self.history['val_acc'], label='Val Acc', alpha=0.7)
        axes[1, 1].plot(self.history['val_f1'], label='Val F1', alpha=0.7)
        axes[1, 1].set_title('Combined Metrics')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(os.path.join(config.LOG_PATH, 'training_history.png'), dpi=300, bbox_inches='tight')
        plt.show()

# ======================
# SIMPLE ANALYZER
# ======================
class ContractAnalyzer:
    """Simple contract analyzer"""

    def __init__(self, model_path=None):
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

        # Load model
        self.model = LegalBERTForContractAnalysis(
            num_compliance_labels=len(config.COMPLIANCE_CATEGORIES),
            num_risk_levels=len(config.RISK_LEVELS)
        )

        if model_path:
            checkpoint = torch.load(model_path, map_location=config.DEVICE)
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            try:
                best_model_path = os.path.join(config.MODEL_PATH, "best_model.pt")
                checkpoint = torch.load(best_model_path, map_location=config.DEVICE)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print(f"{Fore.GREEN}✅ Loaded trained model")
            except:
                print(f"{Fore.YELLOW}⚠️  No trained model found, using initialized weights")

        self.model.to(config.DEVICE)
        self.model.eval()

        print(f"{Fore.GREEN}✅ Contract Analyzer initialized")

    def analyze_contract(self, contract_text):
        """Analyze a contract"""
        start_time = time.time()

        # Tokenize
        encoding = self.tokenizer(
            contract_text,
            truncation=True,
            padding='max_length',
            max_length=config.MAX_LENGTH,
            return_tensors='pt'
        ).to(config.DEVICE)

        # Get predictions
        with torch.no_grad():
            outputs = self.model(encoding['input_ids'], encoding['attention_mask'])

            compliance_probs = torch.sigmoid(outputs['compliance_logits']).cpu().numpy()[0]
            risk_probs = F.softmax(outputs['risk_logits'], dim=-1).cpu().numpy()[0]

        # Get risk level
        risk_level_idx = np.argmax(risk_probs)
        risk_level = config.RISK_LEVELS[risk_level_idx]

        # Get compliance categories
        compliance_categories = []
        for i, prob in enumerate(compliance_probs):
            if prob > 0.3:  # Threshold
                compliance_categories.append({
                    'category': config.COMPLIANCE_CATEGORIES[i],
                    'confidence': float(prob)
                })

        # Simple risk factors
        risk_factors = self._extract_risk_factors(contract_text)

        # Generate recommendations
        recommendations = self._generate_recommendations(risk_level, risk_factors)

        processing_time = time.time() - start_time

        return {
            'risk_analysis': {
                'level': risk_level,
                'confidence': float(risk_probs[risk_level_idx]),
                'probabilities': {config.RISK_LEVELS[i]: float(p) for i, p in enumerate(risk_probs)}
            },
            'compliance_analysis': {
                'categories': compliance_categories
            },
            'risk_factors': risk_factors,
            'recommendations': recommendations,
            'metadata': {
                'processing_time': processing_time,
                'text_length': len(contract_text.split())
            }
        }

    def _extract_risk_factors(self, text):
        """Extract simple risk factors"""
        risk_factors = []
        text_lower = text.lower()

        patterns = {
            'unlimited_liability': (r'unlimited liability|uncapped liability', 'critical'),
            'auto_renewal': (r'auto.*renew|evergreen', 'high'),
            'broad_indemnification': (r'indemnif.*against.*all|hold harmless.*all', 'high'),
            'short_notice': (r'notice.*\d{1,2}\s*days', 'medium'),
            'no_warranty': (r'as is.*where is|without.*warranty', 'medium')
        }

        for factor_id, (pattern, severity) in patterns.items():
            if re.search(pattern, text_lower):
                risk_factors.append({
                    'id': factor_id,
                    'description': factor_id.replace('_', ' ').title(),
                    'severity': severity
                })

        return risk_factors

    def _generate_recommendations(self, risk_level, risk_factors):
        """Generate simple recommendations"""
        recommendations = []

        # Risk-based
        if risk_level in ['high', 'critical']:
            recommendations.append({
                'priority': 'high',
                'action': 'Schedule legal review',
                'reason': f'High risk contract ({risk_level})'
            })

        # Factor-based
        for factor in risk_factors[:2]:
            recommendations.append({
                'priority': factor['severity'],
                'action': f"Review '{factor['description']}' clause",
                'reason': f'Identified as {factor["severity"]} risk'
            })

        return recommendations

# ======================
# MAIN EXECUTION
# ======================
def main():
    """Complete pipeline execution"""
    print(f"{Fore.CYAN}{'='*70}")
    print(f"{Fore.YELLOW}🚀 LEGAL CONTRACT ANALYSIS SYSTEM")
    print(f"{Fore.CYAN}{'='*70}")

    start_time = time.time()

    try:
        # Step 1: Load CUAD data
        print(f"\n{Fore.GREEN}[1/4] Loading CUAD dataset...")
        data_loader = CUADDataLoader()
        cuad_data = data_loader.load_cuad_data()

        if not cuad_data:
            print(f"{Fore.RED}❌ Cannot proceed without CUAD dataset")
            return None

        # Process contracts
        all_contracts = data_loader.process_cuad_contracts(cuad_data, max_contracts=2000)

        print(f"{Fore.GREEN}✓ Total contracts: {len(all_contracts)}")

        # Step 2: Split data
        print(f"\n{Fore.GREEN}[2/4] Preparing datasets...")
        train_size = int(len(all_contracts) * 0.7)
        val_size = int(len(all_contracts) * 0.15)

        train_contracts = all_contracts[:train_size]
        val_contracts = all_contracts[train_size:train_size + val_size]
        test_contracts = all_contracts[train_size + val_size:]

        print(f"  Train: {len(train_contracts)}, Val: {len(val_contracts)}, Test: {len(test_contracts)}")

        # Initialize tokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

        # Create datasets
        train_dataset = LegalContractDataset(train_contracts, tokenizer, is_training=True)
        val_dataset = LegalContractDataset(val_contracts, tokenizer, is_training=False)
        test_dataset = LegalContractDataset(test_contracts, tokenizer, is_training=False)

        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            num_workers=config.NUM_WORKERS,
            pin_memory=config.PIN_MEMORY
        )

        # Step 3: Initialize and train model
        print(f"\n{Fore.GREEN}[3/4] Initializing and training model...")

        model = LegalBERTForContractAnalysis(
            num_compliance_labels=len(config.COMPLIANCE_CATEGORIES),
            num_risk_levels=len(config.RISK_LEVELS)
        )

        print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        # Create trainer
        trainer = LegalBERTTrainer(model, train_loader, val_loader, test_loader)

        # Train
        test_metrics = trainer.train()

        # Step 4: Demonstrate analysis
        print(f"\n{Fore.GREEN}[4/4] Demonstrating analysis...")

        analyzer = ContractAnalyzer()

        # Example contracts
        examples = [
            """DATA PROCESSING ADDENDUM

This Data Processing Addendum ("DPA") forms part of the Master Services Agreement between CloudTech Inc. ("Processor") and HealthCorp ("Controller").

1. PROCESSING OF PERSONAL DATA
Processor shall process Personal Data only on documented instructions from Controller.

2. SECURITY MEASURES
Processor implements measures including encryption and access controls.

3. DATA SUBJECT RIGHTS
Processor shall assist Controller in responding to data subject requests.

4. BREACH NOTIFICATION
Processor shall notify Controller without undue delay upon becoming aware of a Personal Data Breach.

5. INDEMNIFICATION
Processor shall indemnify Controller against all claims arising from Processor's breach of this DPA.

6. GOVERNING LAW
This DPA is governed by laws of the State of California.""",

            """SOFTWARE LICENSE AGREEMENT

This Software License Agreement ("Agreement") is entered into between SoftWare Inc. ("Licensor") and UserCorp ("Licensee").

1. LICENSE GRANT
Licensor grants Licensee non-exclusive license to use the Software.

2. FEES
Licensee shall pay fees of $50,000 annually.

3. WARRANTY
The Software is provided "AS IS" without warranty.

4. LIMITATION OF LIABILITY
Licensor's liability shall not exceed fees paid in preceding 12 months.

5. TERM AND TERMINATION
This Agreement auto-renews annually unless terminated with 30 days notice."""
        ]

        for i, contract in enumerate(examples):
            print(f"\n{Fore.CYAN}{'='*60}")
            print(f"{Fore.YELLOW}📄 EXAMPLE CONTRACT {i+1}")
            print(f"{Fore.CYAN}{'='*60}")

            analysis = analyzer.analyze_contract(contract)

            print(f"\n{Fore.GREEN}📊 Results:")
            print(f"  Risk Level: {analysis['risk_analysis']['level'].upper()}")
            print(f"  Confidence: {analysis['risk_analysis']['confidence']:.1%}")

            print(f"\n{Fore.BLUE}🔍 Compliance Categories:")
            for category in analysis['compliance_analysis']['categories'][:3]:
                print(f"  • {category['category']}: {category['confidence']:.1%}")

            print(f"\n{Fore.MAGENTA}⚠️  Risk Factors:")
            for factor in analysis['risk_factors'][:2]:
                print(f"  • {factor['description']} ({factor['severity']})")

        total_time = time.time() - start_time
        print(f"\n{Fore.CYAN}{'='*70}")
        print(f"{Fore.GREEN}🎉 SYSTEM TRAINING COMPLETE!")
        print(f"{Fore.WHITE}Total time: {total_time:.2f} seconds")
        print(f"{Fore.CYAN}{'='*70}")

        return analyzer, test_metrics

    except Exception as e:
        print(f"\n{Fore.RED}❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None

# ======================
# QUICK DEMO
# ======================
def quick_demo():
    """Quick demo"""
    print(f"{Fore.CYAN}{'='*60}")
    print(f"{Fore.YELLOW}⚡ QUICK DEMO")
    print(f"{Fore.CYAN}{'='*60}")

    analyzer = ContractAnalyzer()

    test_contract = """
    CONFIDENTIALITY AND INDEMNIFICATION AGREEMENT

    This Agreement is made between TechCorp ("Disclosing Party") and Consultant ("Receiving Party").

    1. CONFIDENTIAL INFORMATION
    All technical and business information shared shall be confidential.

    2. INDEMNIFICATION
    Receiving Party shall indemnify and hold harmless Disclosing Party from all claims.

    3. LIABILITY
    Liability under this Agreement is unlimited for breaches of confidentiality.

    4. TERMINATION
    This Agreement auto-renews annually unless terminated with 60 days notice.
    """

    print(f"\nAnalyzing contract...")
    result = analyzer.analyze_contract(test_contract)

    print(f"\n{Fore.GREEN}✅ Analysis Complete!")
    print(f"\nRisk Level: {result['risk_analysis']['level'].upper()}")
    print(f"Confidence: {result['risk_analysis']['confidence']:.1%}")

    return result

# ======================
# ENTRY POINT
# ======================
if __name__ == "__main__":
    print(f"\n{Fore.CYAN}✨ LEGAL AI SYSTEM")
    print(f"{Fore.WHITE}Choose an option:")
    print(f"1. {Fore.GREEN}Train with CUAD dataset")
    print(f"2. {Fore.YELLOW}Quick demo")

    choice = input(f"\n{Fore.WHITE}Enter choice (1 or 2): ").strip()

    if choice == "1":
        main()
    elif choice == "2":
        quick_demo()
    else:
        print(f"{Fore.YELLOW}Running training...")
        main()
