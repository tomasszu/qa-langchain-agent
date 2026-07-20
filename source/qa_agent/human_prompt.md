User question:    
{user_query}


Candidate study questions:    
{candidate_text}


Return JSON with keys:    
- match_found (true/false)    
- matched_id (string or null)    
- confidence (number from 0 to 1)    
- reason (short string)  


Example response format:  
{{  
    "match_found": true,  
    "matched_id": "123",  
    "confidence": 0.9,  
    "reason": "explanation"  
}}