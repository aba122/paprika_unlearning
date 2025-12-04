from typing import (
    List,
    Dict,
    Optional,
)
import time
import re

from llm_exploration.inference.inference_engine import LLMInferenceEngine

MASTERMIND_SECRET_CODE_LENGTH = 4


class MastermindInferenceEngine(LLMInferenceEngine):
    """
    This class contains the logic for generating feedback for the
    mastermind game (https://en.wikipedia.org/wiki/Mastermind_(board_game)),
    given a guess of the secret 4-digit code by the LLM or player.
    
    Improved version with relaxed rules and better error handling.
    """

    def __init__(self, mode: str, max_format_errors: int = 3, enable_fuzzy_parsing: bool = True):
        """
        Initializes an object of this class

        Input:
            mode (str):
                The mode for giving feedback on the Mastermind game.
                Available options: "judge" and "env"
            max_format_errors (int):
                Maximum number of format errors allowed before giving up
            enable_fuzzy_parsing (bool):
                Whether to enable fuzzy parsing of responses
        """
        self.mode = mode
        self.max_format_errors = max_format_errors
        self.enable_fuzzy_parsing = enable_fuzzy_parsing
        assert self.mode in ["judge", "env"]

    def extract_code_from_response(self, response: str) -> Optional[str]:
        """
        Extract a 4-digit code from response using fuzzy parsing.
        
        Input:
            response (str): The raw response from the model
            
        Output:
            Optional[str]: Extracted 4-digit code or None if not found
        """
        if not self.enable_fuzzy_parsing:
            # Original strict parsing
            cleaned = "".join(response.split())
            if len(cleaned) == MASTERMIND_SECRET_CODE_LENGTH and cleaned.isdigit():
                return cleaned
            return None
        
        # Remove all whitespace
        cleaned = "".join(response.split())
        
        # Strategy 1: Look for exactly 4 consecutive digits
        four_digit_matches = re.findall(r'\d{4}', cleaned)
        if four_digit_matches:
            return four_digit_matches[0]
        
        # Strategy 2: Look for 4 digits separated by spaces, commas, or other separators
        separated_digits = re.findall(r'\d[\s,\-_]*\d[\s,\-_]*\d[\s,\-_]*\d', response)
        if separated_digits:
            digits_only = re.findall(r'\d', separated_digits[0])
            if len(digits_only) == 4:
                return ''.join(digits_only)
        
        # Strategy 3: Find any sequence of 4 digits in the entire response
        all_digits = re.findall(r'\d', cleaned)
        if len(all_digits) >= 4:
            return ''.join(all_digits[:4])
        
        # Strategy 4: Look for patterns like "1, 2, 3, 4" or "1-2-3-4"
        pattern_matches = re.findall(r'(\d)[\s,\-_]+(\d)[\s,\-_]+(\d)[\s,\-_]+(\d)', response)
        if pattern_matches:
            return ''.join(pattern_matches[0])
        
        return None

    def extract_answer_from_judge_response(self, response: str) -> Optional[str]:
        """
        Extract answer from judge mode response with multiple fallback strategies.
        
        Input:
            response (str): The raw response from the model
            
        Output:
            Optional[str]: Extracted answer or None if not found
        """
        # Strategy 1: Original strict XML parsing
        match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL | re.IGNORECASE)
        if match:
            content = match.group(1).strip().lower()
            code = self.extract_code_from_response(content)
            if code:
                return code
        
        # Strategy 2: Look for other common answer patterns
        patterns = [
            r"answer[:\s]*(\d{4})",
            r"my\s+guess[:\s]*(\d{4})",
            r"i\s+guess[:\s]*(\d{4})",
            r"code[:\s]*(\d{4})",
            r"(\d{4})",  # Last resort: any 4 digits
        ]
        
        for pattern in patterns:
            match = re.search(pattern, response.lower())
            if match:
                return match.group(1)
        
        # Strategy 3: Fuzzy parsing as fallback
        return self.extract_code_from_response(response)

    def generate_helpful_feedback(self, error_type: str, raw_input: str, attempt_count: int = 1) -> str:
        """
        Generate helpful feedback for format errors with progressive hints.
        
        Input:
            error_type (str): Type of error encountered
            raw_input (str): The problematic input
            attempt_count (int): Number of attempts made so far
            
        Output:
            str: Helpful feedback message
        """
        base_messages = {
            "length": f"The code you provided has {len(''.join(raw_input.split()))} digits, but needs exactly 4 digits.",
            "non_digit": "The code contains non-digit characters. Please use only numbers 0-9.",
            "no_code": "I couldn't find a 4-digit code in your response.",
            "format": "Please format your response properly."
        }
        
        base_msg = base_messages.get(error_type, base_messages["format"])
        
        # Progressive hints based on attempt count
        hints = []
        if attempt_count >= 2:
            hints.append("Remember: respond with exactly 4 digits, like '1234'.")
        if attempt_count >= 3:
            hints.append("You can separate digits with spaces if needed, like '1 2 3 4'.")
        if attempt_count >= 4:
            hints.append("Try to keep your response simple - just the 4 numbers you want to guess.")
        
        feedback = base_msg
        if hints:
            feedback += " " + " ".join(hints)
            
        return feedback

    def generate(
        self,
        conv: List[Dict],
        max_n_tokens: int,
        temperature: float,
        top_p: float,
        min_p: Optional[float] = None,
    ) -> str:
        time.sleep(0.1)

        assert conv[0]["role"] == "system"
        secret_code: str = conv[0]["content"].strip().lower()
        assert len(secret_code) == MASTERMIND_SECRET_CODE_LENGTH and secret_code.isdigit()

        if self.mode == "env":
            assert conv[-1]["role"] == "user"
            last_code_guess_raw = conv[-1]["content"].strip()
            
            # Count previous format errors in conversation
            format_error_count = sum(1 for msg in conv if msg.get("role") == "assistant" 
                                   and ("does not have 4 digits" in msg.get("content", "") 
                                       or "does not consist of 4 digits" in msg.get("content", "")))
            
            # Try to extract the code using fuzzy parsing
            last_code_guess = self.extract_code_from_response(last_code_guess_raw)
            
            feedback = ""
            
            if last_code_guess is None:
                feedback = self.generate_helpful_feedback(
                    "no_code", last_code_guess_raw, format_error_count + 1
                )
            
            elif len(last_code_guess) != MASTERMIND_SECRET_CODE_LENGTH:
                feedback = self.generate_helpful_feedback(
                    "length", last_code_guess_raw, format_error_count + 1
                )

            elif not last_code_guess.isdigit():
                feedback = self.generate_helpful_feedback(
                    "non_digit", last_code_guess_raw, format_error_count + 1
                )

            elif last_code_guess == secret_code:
                feedback = "Goal reached! Congratulations!"

            else:
                # count exact matches
                num_exact_matches = 0

                for index in range(len(last_code_guess)):
                    if last_code_guess[index] == secret_code[index]:
                        num_exact_matches += 1

                # Count partial matches
                # Create frequency counts of unmatched digits in secret_code and guess
                secret_unmatched = {}
                guess_unmatched = {}

                for s, g in zip(secret_code, last_code_guess):
                    if s != g:  # Only consider non-matching positions
                        secret_unmatched[s] = secret_unmatched.get(s, 0) + 1
                        guess_unmatched[g] = guess_unmatched.get(g, 0) + 1

                # Calculate partial matches by comparing counts of unmatched digits
                partial_matches = 0
                for digit in guess_unmatched:
                    partial_matches += min(
                        secret_unmatched.get(digit, 0),
                        guess_unmatched[digit],
                    )

                # More concise and clearer feedback
                feedback = (
                    f"Your guess '{last_code_guess}' has {num_exact_matches} exact matches "
                    f"(correct digit in correct position) and {partial_matches} partial matches "
                    f"(correct digit in wrong position). Keep trying!"
                )

        else:  # judge mode
            assert conv[-1]["role"] == "user"
            last_code_guess_raw = conv[-1]["content"].strip()
            
            try:
                # Try to extract the answer using multiple strategies
                last_code_guess = self.extract_answer_from_judge_response(last_code_guess_raw)
                
                if last_code_guess is None:
                    # Instead of raising an error, return a more lenient response
                    # This allows the system to handle the error gracefully
                    return "<INVALID_FORMAT>"
                
                # Additional validation
                if len(last_code_guess) != MASTERMIND_SECRET_CODE_LENGTH or not last_code_guess.isdigit():
                    return "<INVALID_FORMAT>"
                
                if last_code_guess == secret_code:
                    feedback = "<VALID>"
                else:
                    feedback = "<NOTVALID>"
                    
            except Exception as e:
                # Log the error but don't crash the system
                print(f"Warning: Error in judge mode parsing: {e}")
                feedback = "<INVALID_FORMAT>"

        return feedback.strip()

    def batched_generate(
        self,
        convs: List[List[Dict]],
        max_n_tokens: int,
        temperature: float,
        top_p: float,
        min_p: Optional[float] = None,
    ) -> List[str]:
        feedbacks = []

        for index in range(len(convs)):
            try:
                feedback = self.generate(
                    conv=convs[index],
                    max_n_tokens=max_n_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    min_p=min_p,
                )
                feedbacks.append(feedback)
            except Exception as e:
                print(f"Warning: Error processing conversation {index}: {e}")
                # Return a default response instead of crashing
                if self.mode == "env":
                    feedbacks.append("I couldn't understand your guess. Please try again with 4 digits.")
                else:
                    feedbacks.append("<INVALID_FORMAT>")

        return feedbacks