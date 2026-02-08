use std::fmt;
use std::ops::Deref;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Answer {
    pub text: String,
    pub tokens: Vec<u32>,
    pub generated_tokens: usize,
    pub duration: Duration,
    pub tokens_per_second: f64,
}

impl Answer {
    pub fn as_str(&self) -> &str {
        self.text.as_str()
    }
}

impl AsRef<str> for Answer {
    fn as_ref(&self) -> &str {
        self.text.as_str()
    }
}

impl Deref for Answer {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.text.as_str()
    }
}

impl fmt::Display for Answer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.text.as_str())
    }
}
