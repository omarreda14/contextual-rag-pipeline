"""
LLM Client with flexible endpoint switching.
Supports multiple LLM providers including OpenAI, Anthropic, and local models.
"""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import anthropic
import openai
import requests
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for LLM clients."""
    provider: str = "openai"  # openai, anthropic, local, custom
    model_name: str = "gpt-3.5-turbo"
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    max_tokens: int = 1000
    temperature: float = 0.7
    timeout: int = 30
    custom_headers: Optional[Dict[str, str]] = None


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""
    
    @abstractmethod
    def generate_response(self, prompt: str, system_prompt: str = "", 
                         max_tokens: Optional[int] = None) -> str:
        """Generate a response from the LLM."""
        pass
    
    @abstractmethod
    def generate_chat_response(self, messages: List[Dict[str, str]], 
                              max_tokens: Optional[int] = None) -> str:
        """Generate a response from chat messages."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the LLM service is available."""
        pass


class OpenAIClient(BaseLLMClient):
    """OpenAI API client."""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize OpenAI client."""
        client_kwargs = {}
        
        if self.config.api_key:
            client_kwargs["api_key"] = self.config.api_key
        
        if self.config.api_base:
            client_kwargs["base_url"] = self.config.api_base
        
        self.client = openai.OpenAI(**client_kwargs)
    
    def generate_response(self, prompt: str, system_prompt: str = "", 
                         max_tokens: Optional[int] = None) -> str:
        """Generate response using OpenAI API."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        return self.generate_chat_response(messages, max_tokens)
    
    def generate_chat_response(self, messages: List[Dict[str, str]], 
                              max_tokens: Optional[int] = None) -> str:
        """Generate response from chat messages."""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=self.config.temperature,
                timeout=self.config.timeout
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error(f"OpenAI API error: {e}")
            raise
    
    def is_available(self) -> bool:
        """Check if OpenAI API is available."""
        try:
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=10
            )
            return True
        except Exception as e:
            logger.error(f"OpenAI availability check failed: {e}")
            return False


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude client."""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = None
        self._initialize_client()
    
    def _initialize_client(self):
        """Initialize Anthropic client."""
        client_kwargs = {}
        
        if self.config.api_key:
            client_kwargs["api_key"] = self.config.api_key
        
        self.client = anthropic.Anthropic(**client_kwargs)
    
    def generate_response(self, prompt: str, system_prompt: str = "", 
                         max_tokens: Optional[int] = None) -> str:
        """Generate response using Anthropic API."""
        try:
            messages = [{"role": "user", "content": prompt}]
            
            response = self.client.messages.create(
                model=self.config.model_name,
                max_tokens=max_tokens or self.config.max_tokens,
                temperature=self.config.temperature,
                system=system_prompt,
                messages=messages
            )
            
            return response.content[0].text
            
        except Exception as e:
            logger.error(f"Anthropic API error: {e}")
            raise
    
    def generate_chat_response(self, messages: List[Dict[str, str]], 
                              max_tokens: Optional[int] = None) -> str:
        """Generate response from chat messages."""
        # Convert messages to Anthropic format
        anthropic_messages = []
        system_prompt = ""
        
        for message in messages:
            if message["role"] == "system":
                system_prompt = message["content"]
            else:
                anthropic_messages.append({
                    "role": message["role"],
                    "content": message["content"]
                })
        
        return self.generate_response(
            anthropic_messages[-1]["content"],
            system_prompt,
            max_tokens
        )
    
    def is_available(self) -> bool:
        """Check if Anthropic API is available."""
        try:
            response = self.client.messages.create(
                model=self.config.model_name,
                max_tokens=10,
                messages=[{"role": "user", "content": "test"}]
            )
            return True
        except Exception as e:
            logger.error(f"Anthropic availability check failed: {e}")
            return False


class LocalLLMClient(BaseLLMClient):
    """Local LLM client using Hugging Face transformers."""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.pipeline = None
        self.tokenizer = None
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize local model."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            
            # Add padding token if not present
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype="auto",
                device_map="auto"
            )
            
            self.pipeline = pipeline(
                "text-generation",
                model=model,
                tokenizer=self.tokenizer,
                max_new_tokens=self.config.max_tokens,
                temperature=self.config.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            logger.info(f"Loaded local model: {self.config.model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load local model: {e}")
            raise
    
    def generate_response(self, prompt: str, system_prompt: str = "", 
                         max_tokens: Optional[int] = None) -> str:
        """Generate response using local model."""
        full_prompt = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        
        try:
            response = self.pipeline(
                full_prompt,
                max_new_tokens=max_tokens or self.config.max_tokens,
                return_full_text=False,
                num_return_sequences=1
            )
            
            return response[0]["generated_text"]
            
        except Exception as e:
            logger.error(f"Local model generation error: {e}")
            raise
    
    def generate_chat_response(self, messages: List[Dict[str, str]], 
                              max_tokens: Optional[int] = None) -> str:
        """Generate response from chat messages."""
        # Convert messages to a single prompt
        prompt_parts = []
        for message in messages:
            role = message["role"].upper()
            content = message["content"]
            prompt_parts.append(f"{role}: {content}")
        
        prompt = "\n".join(prompt_parts) + "\nASSISTANT:"
        
        return self.generate_response(prompt, max_tokens=max_tokens)
    
    def is_available(self) -> bool:
        """Check if local model is available."""
        return self.pipeline is not None


class CustomAPIClient(BaseLLMClient):
    """Custom API client for any OpenAI-compatible endpoint."""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.session = requests.Session()
        
        if self.config.custom_headers:
            self.session.headers.update(self.config.custom_headers)
        
        if self.config.api_key:
            self.session.headers["Authorization"] = f"Bearer {self.config.api_key}"
    
    def generate_response(self, prompt: str, system_prompt: str = "", 
                         max_tokens: Optional[int] = None) -> str:
        """Generate response using custom API."""
        messages = []
        
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        
        messages.append({"role": "user", "content": prompt})
        
        return self.generate_chat_response(messages, max_tokens)
    
    def generate_chat_response(self, messages: List[Dict[str, str]], 
                              max_tokens: Optional[int] = None) -> str:
        """Generate response from chat messages."""
        if not self.config.api_base:
            raise ValueError("API base URL is required for custom API client")
        
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "max_tokens": max_tokens or self.config.max_tokens,
            "temperature": self.config.temperature
        }
        
        try:
            response = self.session.post(
                f"{self.config.api_base}/chat/completions",
                json=payload,
                timeout=self.config.timeout
            )
            response.raise_for_status()
            
            data = response.json()
            return data["choices"][0]["message"]["content"]
            
        except Exception as e:
            logger.error(f"Custom API error: {e}")
            raise
    
    def is_available(self) -> bool:
        """Check if custom API is available."""
        if not self.config.api_base:
            return False
        
        try:
            response = self.session.get(
                f"{self.config.api_base}/models",
                timeout=5
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Custom API availability check failed: {e}")
            return False


class LLMClientFactory:
    """Factory for creating LLM clients."""
    
    @staticmethod
    def create_client(config: LLMConfig) -> BaseLLMClient:
        """Create an LLM client of the specified type."""
        clients = {
            "openai": OpenAIClient,
            "anthropic": AnthropicClient,
            "local": LocalLLMClient,
            "custom": CustomAPIClient
        }
        
        if config.provider not in clients:
            raise ValueError(f"Unknown LLM provider: {config.provider}")
        
        return clients[config.provider](config)


class LLMManager:
    """Manager for handling multiple LLM clients with fallback support."""
    
    def __init__(self, configs: List[LLMConfig]):
        self.configs = configs
        self.clients = []
        self.primary_client = None
        
        # Initialize clients
        for config in configs:
            try:
                client = LLMClientFactory.create_client(config)
                if client.is_available():
                    self.clients.append(client)
                    if self.primary_client is None:
                        self.primary_client = client
                        logger.info(f"Primary LLM client: {config.provider} - {config.model_name}")
                else:
                    logger.warning(f"LLM client not available: {config.provider} - {config.model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize LLM client {config.provider}: {e}")
        
        if not self.clients:
            raise RuntimeError("No LLM clients are available")
    
    def generate_response(self, prompt: str, system_prompt: str = "", 
                         max_tokens: Optional[int] = None) -> str:
        """Generate response with fallback support."""
        for i, client in enumerate(self.clients):
            try:
                response = client.generate_response(prompt, system_prompt, max_tokens)
                if i > 0:  # Used fallback
                    logger.info(f"Used fallback client: {type(client).__name__}")
                return response
            except Exception as e:
                logger.warning(f"Client {type(client).__name__} failed: {e}")
                if i == len(self.clients) - 1:
                    # Last client failed
                    raise
                continue
        
        raise RuntimeError("All LLM clients failed")
    
    def generate_chat_response(self, messages: List[Dict[str, str]], 
                              max_tokens: Optional[int] = None) -> str:
        """Generate chat response with fallback support."""
        for i, client in enumerate(self.clients):
            try:
                response = client.generate_chat_response(messages, max_tokens)
                if i > 0:  # Used fallback
                    logger.info(f"Used fallback client: {type(client).__name__}")
                return response
            except Exception as e:
                logger.warning(f"Client {type(client).__name__} failed: {e}")
                if i == len(self.clients) - 1:
                    # Last client failed
                    raise
                continue
        
        raise RuntimeError("All LLM clients failed")
    
    def get_available_clients(self) -> List[str]:
        """Get list of available client types."""
        return [type(client).__name__ for client in self.clients]
