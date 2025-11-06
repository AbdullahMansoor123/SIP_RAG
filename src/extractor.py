"""
Structured data extractor for different document types.
"""

import re
import json
from typing import Optional, Dict, Any
from datetime import datetime
import phonenumbers
import ollama
from src import config


class DataExtractor:
    """Extracts structured data from classified documents."""
    
    def __init__(self):
        """Initialize the data extractor."""
        # Set Ollama host if custom URL is provided
        if config.OLLAMA_BASE_URL != "http://localhost:11434":
            import os
            os.environ['OLLAMA_HOST'] = config.OLLAMA_BASE_URL
    
    def extract(self, text: str, doc_class: str, filename: str) -> Dict[str, Any]:
        """
        Extract structured data based on document class.
        
        Args:
            text: Document text content
            doc_class: Document classification label
            filename: Name of the document file
            
        Returns:
            Dictionary with extracted fields
        """
        if doc_class == "Invoice":
            return self.extract_invoice(text)
        elif doc_class == "Resume":
            return self.extract_resume(text)
        elif doc_class == "Utility Bill":
            return self.extract_utility_bill(text)
        else:
            return {}
    
    def extract_invoice(self, text: str) -> Dict[str, Any]:
        """Extract invoice-specific fields."""
        result = {}
        
        # Extract invoice number using patterns and LLM
        invoice_number = self._extract_invoice_number(text)
        if invoice_number:
            result["invoice_number"] = invoice_number
        
        # Extract date
        date = self._extract_date(text)
        if date:
            result["date"] = date
        
        # Extract company name using LLM
        company = self._extract_company_name(text)
        if company:
            result["company"] = company
        
        # Extract total amount
        total_amount = self._extract_amount(text, is_total=True)
        if total_amount is not None:
            result["total_amount"] = total_amount
        
        return result
    
    def extract_resume(self, text: str) -> Dict[str, Any]:
        """Extract resume-specific fields."""
        result = {}
        
        # Extract name using LLM
        name = self._extract_name(text)
        if name:
            result["name"] = name
        
        # Extract email
        email = self._extract_email(text)
        if email:
            result["email"] = email
        
        # Extract phone
        phone = self._extract_phone(text)
        if phone:
            result["phone"] = phone
        
        # Extract experience years
        experience_years = self._extract_experience_years(text)
        if experience_years is not None:
            result["experience_years"] = experience_years
        
        return result
    
    def extract_utility_bill(self, text: str) -> Dict[str, Any]:
        """Extract utility bill-specific fields."""
        result = {}
        
        # Extract account number using LLM
        account_number = self._extract_account_number(text)
        if account_number:
            result["account_number"] = account_number
        
        # Extract date
        date = self._extract_date(text)
        if date:
            result["date"] = date
        
        # Extract amount
        amount = self._extract_amount(text)
        if amount is not None:
            result["amount"] = amount
        
        # Extract utility type
        utility_type = self._extract_utility_type(text)
        if utility_type:
            result["utility_type"] = utility_type
        
        return result
    
    def _extract_date(self, text: str) -> Optional[str]:
        """Extract date using regex patterns."""
        for pattern in config.DATE_PATTERNS:
            matches = re.findall(pattern, text)
            if matches:
                # Try to parse and format the first date found
                try:
                    date_str = matches[0]
                    # Try different formats
                    for fmt in ["%Y-%m-%d", "%m/%d/%Y", "%m-%d-%Y"]:
                        try:
                            dt = datetime.strptime(date_str, fmt)
                            return dt.strftime("%Y-%m-%d")
                        except ValueError:
                            continue
                except Exception:
                    pass
        return None
    
    def _extract_email(self, text: str) -> Optional[str]:
        """Extract email address."""
        matches = re.findall(config.EMAIL_PATTERN, text)
        return matches[0] if matches else None
    
    def _extract_phone(self, text: str) -> Optional[str]:
        """Extract phone number."""
        matches = re.findall(config.PHONE_PATTERN, text)
        if matches:
            try:
                # Parse and format phone number
                phone_str = matches[0] if isinstance(matches[0], str) else ''.join(matches[0])
                parsed = phonenumbers.parse(phone_str, "US")
                return phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.NATIONAL)
            except Exception:
                return matches[0] if isinstance(matches[0], str) else ''.join(matches[0])
        return None
    
    def _extract_amount(self, text: str, is_total: bool = False) -> Optional[float]:
        """Extract monetary amount."""
        # Look for amounts with $ sign or "total" keyword
        if is_total:
            # Look for "total" or "amount due" patterns
            total_patterns = [
                r'(?:total|amount due|balance)[\s:]*\$?(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)',
                r'\$(\d{1,3}(?:,\d{3})*(?:\.\d{2})?)[\s]*(?:total|due)',
            ]
            for pattern in total_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    try:
                        amount_str = matches[-1].replace(',', '')
                        return float(amount_str)
                    except ValueError:
                        continue
        
        # General amount extraction
        matches = re.findall(config.AMOUNT_PATTERN, text)
        amounts = []
        for match in matches:
            try:
                amount_str = match.replace('$', '').replace(',', '')
                amounts.append(float(amount_str))
            except ValueError:
                continue
        
        # Return the largest amount found (likely the total)
        return max(amounts) if amounts else None
    
    def _extract_invoice_number(self, text: str) -> Optional[str]:
        """Extract invoice number using LLM."""
        prompt = f"""Extract the invoice number from the following text. Return only the invoice number, nothing else.

Text: {text[:500]}

Invoice number:"""
        
        try:
            response = ollama.generate(
                model=config.OLLAMA_MODEL,
                prompt=prompt,
                options={"temperature": 0.1, "num_predict": 50}
            )
            invoice_num = response['response'].strip()
            # Clean up the response
            invoice_num = re.sub(r'[^\w\-]', '', invoice_num)
            return invoice_num if invoice_num else None
        except Exception as e:
            print(f"Error extracting invoice number with LLM: {e}")
            # Fallback to regex
            patterns = [
                r'invoice[#\s:]*([A-Z0-9\-]+)',
                r'inv[#\s:]*([A-Z0-9\-]+)',
                r'#\s*([A-Z0-9\-]+)',
            ]
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                if matches:
                    return matches[0]
            return None
    
    def _extract_company_name(self, text: str) -> Optional[str]:
        """Extract company name using LLM."""
        prompt = f"""Extract the company name (the business/organization name) from the following text. Return only the company name, nothing else.

Text: {text[:500]}

Company name:"""
        
        try:
            response = ollama.generate(
                model=config.OLLAMA_MODEL,
                prompt=prompt,
                options={"temperature": 0.1, "num_predict": 50}
            )
            company = response['response'].strip()
            # Clean up the response
            company = re.sub(r'\n.*', '', company).strip()
            return company if company else None
        except Exception as e:
            print(f"Error extracting company name with LLM: {e}")
            return None
    
    def _extract_name(self, text: str) -> Optional[str]:
        """Extract person's name from resume using LLM."""
        prompt = f"""Extract the person's full name from the following resume text. Return only the name, nothing else.

Text: {text[:500]}

Name:"""
        
        try:
            response = ollama.generate(
                model=config.OLLAMA_MODEL,
                prompt=prompt,
                options={"temperature": 0.1, "num_predict": 50}
            )
            name = response['response'].strip()
            name = re.sub(r'\n.*', '', name).strip()
            return name if name else None
        except Exception as e:
            print(f"Error extracting name with LLM: {e}")
            return None
    
    def _extract_experience_years(self, text: str) -> Optional[int]:
        """Extract years of experience from resume."""
        # Look for patterns like "5 years", "5+ years", "5 years of experience"
        patterns = [
            r'(\d+)\+?\s*years?\s*(?:of\s*)?experience',
            r'experience[:\s]+(\d+)\+?\s*years?',
            r'(\d+)\s*years?\s*(?:of\s*)?(?:professional|work|industry)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                try:
                    return int(matches[0])
                except ValueError:
                    continue
        
        # Try LLM extraction as fallback
        prompt = f"""Extract the number of years of work experience from the following resume text. Return only the number, nothing else.

Text: {text[:500]}

Years of experience:"""
        
        try:
            response = ollama.generate(
                model=config.OLLAMA_MODEL,
                prompt=prompt,
                options={"temperature": 0.1, "num_predict": 10}
            )
            years_str = response['response'].strip()
            years_str = re.sub(r'[^\d]', '', years_str)
            if years_str:
                return int(years_str)
        except Exception as e:
            print(f"Error extracting experience years with LLM: {e}")
        
        return None
    
    def _extract_account_number(self, text: str) -> Optional[str]:
        """Extract account number from utility bill."""
        patterns = [
            r'account[#\s:]*([A-Z0-9\-]+)',
            r'acct[#\s:]*([A-Z0-9\-]+)',
            r'account\s*number[:\s]+([A-Z0-9\-]+)',
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                return matches[0]
        
        return None
    
    def _extract_utility_type(self, text: str) -> Optional[str]:
        """Extract utility type (electric, water, gas, etc.)."""
        utility_types = ["electric", "electricity", "water", "gas", "internet", "phone", "cable"]
        
        text_lower = text.lower()
        for util_type in utility_types:
            if util_type in text_lower:
                return util_type.capitalize()
        
        return None

