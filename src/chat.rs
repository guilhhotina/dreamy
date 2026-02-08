use candle_nn::Activation;

pub const START_OF_TURN: &str = "<start_of_turn>";
pub const END_OF_TURN: &str = "<end_of_turn>";

pub fn format_single_turn(user_input: &str) -> String {
    let mut s = String::new();
    s.push_str(START_OF_TURN);
    s.push_str("user\n");
    s.push_str(user_input);
    s.push('\n');
    s.push_str(END_OF_TURN);
    s.push('\n');
    s.push_str(START_OF_TURN);
    s.push_str("model\n");
    s
}

pub fn truncate_at_end_of_turn(s: &mut String) -> bool {
    if let Some(idx) = s.find(END_OF_TURN) {
        s.truncate(idx);
        return true;
    }
    false
}

pub fn parse_activation(s: &str) -> Activation {
    match s {
        "gelu" => Activation::Gelu,
        "gelu_pytorch_tanh" => Activation::GeluPytorchTanh,
        "relu" => Activation::Relu,
        "silu" => Activation::Silu,
        _ => Activation::Gelu,
    }
}
