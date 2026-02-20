"""
Modulo per Feature Extraction: OpenL3 + Contrastive Predictive Coding
Fase 1 della pipeline Recup Generale
"""

import numpy as np
import librosa
import openl3
import torch
import torch.nn as nn
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class FeatureConfig:
    """Configurazione per l'estrazione delle feature"""
    sample_rate: int = 48000
    hop_size: float = 0.1  # secondi
    window_size: float = 1.0  # secondi
    openl3_embedding_size: int = 6144
    openl3_content_type: str = "music"
    cpc_hidden_dim: int = 256
    cpc_num_predictions: int = 12
    use_mel_spectrogram: bool = True
    n_mels: int = 128


class CPCEncoder(nn.Module):
    """
    Contrastive Predictive Coding Encoder
    Implementa l'apprendimento autosupervisionato per catturare slow features
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        
        # Encoder: trasforma embedding OpenL3 in rappresentazione latente
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # Autoregressive model (GRU): costruisce il contesto temporale
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: embeddings OpenL3 [batch, time, features]
        Returns:
            z: rappresentazioni latenti [batch, time, hidden]
            c: contesti temporali [batch, time, hidden]
        """
        # Encode
        z = self.encoder(x)
        
        # Autoregressive context
        c, _ = self.gru(z)
        
        return z, c


class CPCModel(nn.Module):
    """
    Modello CPC completo con prediction head
    Massimizza mutual information tra contesto e future representations
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 256, num_predictions: int = 12):
        super().__init__()
        
        self.encoder = CPCEncoder(input_dim, hidden_dim)
        self.num_predictions = num_predictions
        
        # Prediction heads per ogni step futuro
        self.predictors = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim)
            for _ in range(num_predictions)
        ])
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Estrae rappresentazioni contestuali dal segnale
        """
        z, c = self.encoder(x)
        return c
    
    def compute_loss(self, x: torch.Tensor) -> torch.Tensor:
        """
        Calcola la loss contrastiva per il training
        """
        z, c = self.encoder(x)
        batch_size, seq_len, _ = z.shape
        
        total_loss = 0
        
        for k in range(1, self.num_predictions + 1):
            if seq_len - k <= 0:
                break
                
            # Contesto al tempo t
            context = c[:, :-k, :]
            
            # Target: rappresentazione al tempo t+k
            target = z[:, k:, :]
            
            # Predizione
            pred = self.predictors[k-1](context)
            
            # InfoNCE loss
            # Positive: allineamento tra predizione e target reale
            pos_score = torch.sum(pred * target, dim=-1)
            
            # Negative: confronto con samples random dal batch
            neg_samples = z[torch.randperm(batch_size), k:, :]
            neg_score = torch.sum(pred * neg_samples, dim=-1)
            
            # Contrastive loss
            loss = -torch.mean(pos_score - torch.logsumexp(
                torch.stack([pos_score, neg_score]), dim=0
            ))
            
            total_loss += loss
            
        return total_loss / self.num_predictions


class AudioFeatureExtractor:
    """
    Estrattore principale di feature audio
    Combina OpenL3 + CPC come descritto nel documento
    """
    
    def __init__(self, config: Optional[FeatureConfig] = None):
        self.config = config or FeatureConfig()
        
        # Carica modello OpenL3 pre-addestrato
        self.openl3_model = openl3.models.load_audio_embedding_model(
            input_repr="mel256",
            content_type=self.config.openl3_content_type,
            embedding_size=self.config.openl3_embedding_size
        )
        
        # Inizializza modello CPC
        self.cpc_model = CPCModel(
            input_dim=self.config.openl3_embedding_size,
            hidden_dim=self.config.cpc_hidden_dim,
            num_predictions=self.config.cpc_num_predictions
        )
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cpc_model.to(self.device)
        
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """Carica file audio e resample al sample rate target"""
        audio, sr = librosa.load(audio_path, sr=self.config.sample_rate, mono=True)
        return audio, sr
    
    def extract_openl3_embeddings(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Estrae embeddings OpenL3 dal segnale audio
        
        Returns:
            embeddings: array [time_steps, embedding_dim]
        """
        embeddings, timestamps = openl3.get_audio_embedding(
            audio,
            sr,
            model=self.openl3_model,
            hop_size=self.config.hop_size,
            verbose=0
        )
        
        return embeddings
    
    def apply_cpc(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Applica CPC agli embeddings per estrarre slow features contestuali
        
        Args:
            embeddings: [time, features] array da OpenL3
            
        Returns:
            contextual_embeddings: [time, cpc_hidden_dim]
        """
        # Converti a tensor
        x = torch.FloatTensor(embeddings).unsqueeze(0).to(self.device)
        
        # Estrai contesto
        with torch.no_grad():
            self.cpc_model.eval()
            contextual = self.cpc_model(x)
        
        return contextual.squeeze(0).cpu().numpy()
    
    def extract_features(self, audio_path: str, use_cpc: bool = True) -> dict:
        """
        Pipeline completa di estrazione feature
        
        Args:
            audio_path: percorso file audio
            use_cpc: se True, applica CPC sopra OpenL3
            
        Returns:
            dict con:
                - 'embeddings': feature estratte [time, dim]
                - 'timestamps': array di timestamp
                - 'sr': sample rate
                - 'duration': durata in secondi
        """
        # Carica audio
        audio, sr = self.load_audio(audio_path)
        duration = len(audio) / sr
        
        # Estrai OpenL3
        print("Estraendo OpenL3 embeddings...")
        openl3_emb = self.extract_openl3_embeddings(audio, sr)
        
        # Applica CPC se richiesto
        if use_cpc:
            print("Applicando Contrastive Predictive Coding...")
            final_embeddings = self.apply_cpc(openl3_emb)
        else:
            final_embeddings = openl3_emb
        
        # Calcola timestamps
        timestamps = np.arange(len(final_embeddings)) * self.config.hop_size
        
        return {
            'embeddings': final_embeddings,
            'timestamps': timestamps,
            'sr': sr,
            'duration': duration,
            'raw_openl3': openl3_emb
        }
    
    def extract_chroma_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Estrae feature cromatiche per integrazione ibrida
        Opzionale: può essere concatenato con OpenL3
        """
        chroma = librosa.feature.chroma_cqt(
            y=audio,
            sr=sr,
            hop_length=int(sr * self.config.hop_size)
        )
        return chroma.T  # [time, 12]


def extract_hybrid_features(audio_path: str, config: Optional[FeatureConfig] = None) -> dict:
    """
    Funzione wrapper per estrazione ibrida OpenL3 + Chroma + CPC
    Approccio consigliato nel documento
    """
    extractor = AudioFeatureExtractor(config)
    
    # Carica audio
    audio, sr = extractor.load_audio(audio_path)
    
    # OpenL3 embeddings
    openl3_emb = extractor.extract_openl3_embeddings(audio, sr)
    
    # Chroma features
    chroma = extractor.extract_chroma_features(audio, sr)
    
    # Allinea lunghezze (possono differire leggermente)
    min_len = min(len(openl3_emb), len(chroma))
    openl3_emb = openl3_emb[:min_len]
    chroma = chroma[:min_len]
    
    # Concatena
    hybrid_emb = np.concatenate([openl3_emb, chroma], axis=1)
    
    # Applica CPC
    final_embeddings = extractor.apply_cpc(hybrid_emb)
    
    timestamps = np.arange(len(final_embeddings)) * config.hop_size if config else np.arange(len(final_embeddings)) * 0.1
    
    return {
        'embeddings': final_embeddings,
        'timestamps': timestamps,
        'sr': sr,
        'duration': len(audio) / sr
    }


if __name__ == "__main__":
    # Test della pipeline
    print("=== Test Feature Extraction Pipeline ===")
    
    # Configurazione
    config = FeatureConfig()
    extractor = AudioFeatureExtractor(config)
    
    # Esempio: generazione di audio sintetico per test
    sr = config.sample_rate
    duration = 10  # secondi
    t = np.linspace(0, duration, int(sr * duration))
    
    # Segnale test: combinazione di sinusoidi
    test_audio = (
        np.sin(2 * np.pi * 440 * t) +  # La4
        0.5 * np.sin(2 * np.pi * 554.37 * t)  # Do#5
    )
    
    print(f"Durata audio test: {duration}s")
    print(f"Shape audio: {test_audio.shape}")
    
    # Estrai embeddings
    print("\nEstrazione OpenL3...")
    openl3_emb = extractor.extract_openl3_embeddings(test_audio, sr)
    print(f"OpenL3 embeddings shape: {openl3_emb.shape}")
    
    print("\nApplicazione CPC...")
    contextual_emb = extractor.apply_cpc(openl3_emb)
    print(f"Contextual embeddings shape: {contextual_emb.shape}")
    
    print("\n✓ Pipeline funzionante!")