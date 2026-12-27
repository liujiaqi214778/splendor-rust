//! Texas Hold'em CLI table renderer (2–10 players), command parser, and help text.

use serde_json::{Value, json};

use crate::render::{box_divider, box_line, json_slice, pad_right};

fn color_card(card: &Value) -> String {
    if card["hidden"].as_bool().unwrap_or(false) {
        return "\x1b[90m[??]\x1b[0m".to_string();
    }
    let lbl = card["label"].as_str().unwrap_or("??");
    let red = lbl.contains('♥') || lbl.contains('♦');
    if red {
        format!("\x1b[1;31m[{lbl}]\x1b[0m")
    } else {
        format!("\x1b[1;37m[{lbl}]\x1b[0m")
    }
}

pub fn render_board(view: &Value, viewer: &str) -> String {
    let w = 92;
    let hand_no = view["hand_num"].as_u64().unwrap_or(1);
    let max_hands = view["max_hands"].as_u64().unwrap_or(0);
    let hand_tag = if max_hands > 0 {
        format!("Hand #{hand_no}/{max_hands}")
    } else {
        format!("Hand #{hand_no}")
    };
    let street = view["street"].as_str().unwrap_or("PREFLOP");
    let sb = view["small_blind"].as_u64().unwrap_or(5);
    let bb = view["big_blind"].as_u64().unwrap_or(10);
    let pot = view["pot"].as_u64().unwrap_or(0);
    let cur_bet = view["current_bet"].as_u64().unwrap_or(0);
    let to_call = view["to_call"].as_u64().unwrap_or(0);
    let min_raise_to = view["min_raise_to"].as_u64().unwrap_or(0);
    let current = view["current_player"].as_str().unwrap_or("-");
    let is_over = view["is_over"].as_bool().unwrap_or(false);
    let players = json_slice(&view["players"]);
    let is_seated = players.iter().any(|p| p["name"].as_str() == Some(viewer));

    let turn_banner = if is_over {
        "\x1b[32;1mMATCH OVER\x1b[0m".to_string()
    } else if !is_seated {
        format!("\x1b[36;1mSPECTATING\x1b[0m | Turn: {current}")
    } else if current == viewer {
        "\x1b[32;1mYOUR TURN\x1b[0m".to_string()
    } else {
        format!("Turn: {current}")
    };

    let mut lines = vec![
        box_divider(w, '='),
        box_line(
            &format!("\x1b[1mTEXAS HOLD'EM\x1b[0m | {hand_tag} | Blinds {sb}/{bb} | {street} | {turn_banner}"),
            w,
        ),
        box_divider(w, '-'),
    ];

    // Community board & pot
    let board = json_slice(&view["board"]);
    let mut board_slots: Vec<String> = (0..5)
        .map(|i| {
            board
                .get(i)
                .map(color_card)
                .unwrap_or_else(|| "\x1b[90m[  ]\x1b[0m".to_string())
        })
        .collect();
    let board_str = board_slots.drain(..).collect::<Vec<_>>().join(" ");
    lines.push(box_line(
        &format!("Board:  {board_str}    \x1b[1;33mPOT: {pot}\x1b[0m  (Bet: {cur_bet})"),
        w,
    ));

    let side_pots = json_slice(&view["side_pots"]);
    if side_pots.len() > 1 {
        let sp_str = side_pots
            .iter()
            .enumerate()
            .map(|(i, sp)| format!("P{}:{}", i + 1, sp["amount"].as_u64().unwrap_or(0)))
            .collect::<Vec<_>>()
            .join(" | ");
        lines.push(box_line(&format!("Side Pots: {sp_str}"), w));
    }

    if let Some(lh) = view["last_hand"].as_object()
        && let Some(sum) = lh.get("summary").and_then(|s| s.as_str())
    {
        lines.push(box_line(&format!("\x1b[90mLast: {sum}\x1b[0m"), w));
    }

    lines.push(box_divider(w, '-'));
    lines.push(box_line("Seats:", w));

    for p in players {
        let seat = p["seat"].as_u64().unwrap_or(0);
        let name = p["name"].as_str().unwrap_or("?");
        let chips = p["chips"].as_u64().unwrap_or(0);
        let bet = p["street_bet"].as_u64().unwrap_or(0);
        let folded = p["folded"].as_bool().unwrap_or(false);
        let all_in = p["all_in"].as_bool().unwrap_or(false);
        let elim = p["eliminated"].as_bool().unwrap_or(false);

        let mut tags = Vec::new();
        if p["is_button"].as_bool().unwrap_or(false) {
            tags.push("BTN");
        }
        if p["is_sb"].as_bool().unwrap_or(false) {
            tags.push("SB");
        }
        if p["is_bb"].as_bool().unwrap_or(false) {
            tags.push("BB");
        }
        let pos_tag = if tags.is_empty() {
            String::new()
        } else {
            format!("[{}]", tags.join("/"))
        };

        let status = if elim {
            "\x1b[90mOUT\x1b[0m"
        } else if folded {
            "\x1b[90mFOLD\x1b[0m"
        } else if all_in {
            "\x1b[33;1mALL-IN\x1b[0m"
        } else if !is_over && name == current {
            "\x1b[32;1mACTING\x1b[0m"
        } else {
            ""
        };

        let hole = json_slice(&p["hole"]);
        let hole_str = if hole.is_empty() {
            String::new()
        } else {
            hole.iter().map(color_card).collect::<Vec<_>>().join(" ")
        };

        let ptr = if !is_over && name == current { ">" } else { " " };
        let you = if name == viewer { " (YOU)" } else { "" };
        let left = pad_right(&format!("{ptr} S{seat:<2} {name}{you} {pos_tag}"), 34);
        let mid = pad_right(&format!("Chips:{chips:<6} Bet:{bet:<5}"), 26);
        let right = format!("{hole_str}  {status}");
        lines.push(box_line(&format!("{left} {mid} {right}"), w));
    }

    lines.push(box_divider(w, '-'));
    if !is_over && current == viewer {
        let mut hint = if to_call == 0 {
            "Actions: 'c' (check)".to_string()
        } else {
            format!("Actions: 'f' (fold) | 'c' (call {to_call})")
        };
        if view["can_raise"].as_bool().unwrap_or(false) {
            hint.push_str(&format!(" | 'r <amt>' (min {min_raise_to}) | 'a' (all-in)"));
        }
        lines.push(box_line(&hint, w));
    } else {
        lines.push(box_line(
            "Commands: f (fold) | c (check/call) | r <amt> (raise to) | a (all-in) | auto <id|off>",
            w,
        ));
    }
    lines.push(box_divider(w, '='));
    lines.join("\n")
}

pub fn parse_command(tokens: &[&str]) -> Result<Value, String> {
    let Some(&head) = tokens.first() else {
        return Err("Empty command".to_string());
    };
    match head.to_lowercase().as_str() {
        "f" | "fold" => Ok(json!({ "type": "fold" })),
        "c" | "check" | "call" | "x" => Ok(json!({ "type": "check_call" })),
        "a" | "allin" | "all-in" | "jam" | "shove" => Ok(json!({ "type": "all_in" })),
        "r" | "raise" | "b" | "bet" => {
            let Some(&raw) = tokens.get(1) else {
                return Err("Usage: r <total_street_amount>  (e.g. 'r 40')".to_string());
            };
            let amt: u32 = raw
                .parse()
                .map_err(|_| format!("Invalid bet/raise amount '{raw}' (expected integer)"))?;
            Ok(json!({ "type": "raise_to", "amount": amt }))
        }
        other => Err(format!(
            "Unknown TexasHoldem command '{other}'. Use: f, c, r <amt>, a, board, auto, help."
        )),
    }
}

pub fn help() -> &'static str {
    "Texas Hold'em Commands (2-10 players):\n\
  f / fold               Fold your hand (checks if no bet to call)\n\
  c / check / call       Check (if 0 to call) or Call the current bet\n\
  r <amt> / b <amt>      Bet or Raise TO total street amount <amt> (e.g. 'r 40')\n\
  a / allin              Go all-in with your remaining stack\n\
  board                  Redraw the poker table\n\
  auto <list|id|off>     Delegate your seat to a server bot\n\
  leave / cd ..          Leave room back to lobby\n\
  chat <msg>             Send a table message\n\
  set <k> <v>            Pre-game settings: starting_chips, small_blind, max_hands, timeout"
}

pub fn command_help(cmd: &str) -> Option<&'static str> {
    match cmd.to_lowercase().as_str() {
        "f" | "fold" => Some("Usage: f | fold\n  Surrender your hand and forfeit chips already in the pot."),
        "c" | "check" | "call" | "x" => Some("Usage: c | check | call\n  Check for free or match the current street bet."),
        "r" | "raise" | "b" | "bet" => Some("Usage: r <amount> | b <amount>\n  Bet or raise TO total street amount <amount> (must be >= min_raise_to or all-in)."),
        "a" | "allin" | "all-in" => Some("Usage: a | allin\n  Push all remaining chips into the pot."),
        _ => None,
    }
}
