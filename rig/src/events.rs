//! Reads the XML that `wevtutil qe System /f:xml` prints and sorts the records.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Fault,
    /// The hardware corrected a PCIe error: worth reporting, but no work was lost.
    LinkError,
    LogCleared,
    Other,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub record: u64,
    pub kind: EventKind,
}

/// Display drivers of other vendors, as event 4101 names them.
const OTHER_DRIVERS: [&str; 3] = ["igfx", "igdkmd", "nvlddmkm"];

pub fn parse(xml: &str) -> Result<Vec<Event>, String> {
    let mut events = Vec::new();
    let mut rest = xml;
    while let Some(start) = find_event(rest) {
        expect_blank(&rest[..start])?;
        let (record, after) = rest[start..]
            .split_once("</Event>")
            .ok_or("event log output ends inside a record")?;
        events.push(parse_event(record)?);
        rest = after;
    }
    expect_blank(rest)?;
    Ok(events)
}

/// Text outside the records is a message or damage. It must not read as "no record matched".
fn expect_blank(between: &str) -> Result<(), String> {
    let text = between.trim_start_matches('\u{feff}').trim();
    let text = match text.strip_prefix("<?xml") {
        Some(declaration) => declaration.split_once("?>").map_or(text, |(_, t)| t.trim()),
        None => text,
    };
    if text.is_empty() {
        return Ok(());
    }
    let start: String = text.chars().take(80).collect();
    Err(format!(
        "event log output holds text that is not a record: `{start}`"
    ))
}

/// `<Event` also begins `<EventID>`, `<EventData>` and `<EventRecordID>`.
fn find_event(xml: &str) -> Option<usize> {
    xml.match_indices("<Event")
        .map(|(at, _)| at)
        .find(|at| xml[at + "<Event".len()..].starts_with([' ', '>']))
}

fn parse_event(xml: &str) -> Result<Event, String> {
    let number = |tag: &str| text_of(xml, tag).and_then(|t| t.trim().parse::<u64>().ok());
    let provider = attribute(xml, "Provider", "Name").ok_or("event record without a provider")?;
    let id = number("EventID").ok_or("event record without an event ID")?;
    let record = number("EventRecordID").ok_or("event record without a record number")?;
    let first_data = text_of(xml, "Data").unwrap_or_default();
    // The first Channel names the log this record is in; the one under UserData names the cleared log.
    let cleared_log = xml
        .split_once("<UserData")
        .and_then(|(_, user_data)| text_of(user_data, "Channel"));
    Ok(Event {
        record,
        kind: classify(provider, id, first_data, cleared_log),
    })
}

fn classify(provider: &str, id: u64, first_data: &str, cleared_log: Option<&str>) -> EventKind {
    match (provider, id) {
        // An unknown driver name counts: missing a fault is worse than stopping for nothing.
        ("Display", 4101) => {
            let driver = first_data.trim().to_ascii_lowercase();
            if OTHER_DRIVERS.iter().any(|d| driver.starts_with(d)) {
                EventKind::Other
            } else {
                EventKind::Fault
            }
        }
        ("Display", 4109) => EventKind::Fault,
        ("Microsoft-Windows-WHEA-Logger", 17 | 25 | 27 | 41 | 43 | 45) => EventKind::LinkError,
        (
            "Microsoft-Windows-WHEA-Logger",
            1 | 16 | 18 | 20 | 22 | 24 | 26 | 29 | 40 | 42 | 44 | 46 | 48,
        ) => EventKind::Fault,
        ("Microsoft-Windows-WER-SystemErrorReporting", 1000 | 1001) => EventKind::Fault,
        ("Microsoft-Windows-Kernel-Power", 41) => EventKind::Fault,
        // The System log also records that another log was cleared, which hides no fault here.
        ("Microsoft-Windows-Eventlog", 104) => match cleared_log {
            Some(log) if !log.trim().eq_ignore_ascii_case("System") => EventKind::Other,
            _ => EventKind::LogCleared,
        },
        _ => EventKind::Other,
    }
}

/// The start tag's inner text and what follows it, for the first element named exactly `tag`.
fn element<'a>(xml: &'a str, tag: &str) -> Option<(&'a str, &'a str)> {
    let open = format!("<{tag}");
    let mut from = 0;
    while let Some(at) = xml[from..].find(&open) {
        let after = &xml[from + at + open.len()..];
        if after.starts_with([' ', '>', '/', '\t', '\r', '\n']) {
            return after.split_once('>');
        }
        from += at + open.len();
    }
    None
}

fn text_of<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let (attributes, after) = element(xml, tag)?;
    if attributes.ends_with('/') {
        return Some("");
    }
    after.split_once("</").map(|(text, _)| text)
}

fn attribute<'a>(xml: &'a str, tag: &str, name: &str) -> Option<&'a str> {
    let (attributes, _) = element(xml, tag)?;
    let (_, value) = attributes.split_once(&format!(" {name}="))?;
    let quote = value.chars().next().filter(|c| matches!(c, '\'' | '"'))?;
    value[1..].split_once(quote).map(|(text, _)| text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(xml: &str) -> EventKind {
        let events = parse(xml).unwrap();
        assert_eq!(events.len(), 1, "{events:?}");
        events[0].kind
    }

    fn event(provider: &str, id: u64, data: &str) -> String {
        format!(
            "<Event xmlns='http://schemas.microsoft.com/win/2004/08/events/event'><System><Provider Name='{provider}'/><EventID Qualifiers='0'>{id}</EventID><EventRecordID>7</EventRecordID><Channel>System</Channel></System><EventData>{data}</EventData></Event>"
        )
    }

    #[test]
    fn a_long_log_is_read_quickly() {
        let padding = "x".repeat(1500);
        let xml = event("Microsoft-Windows-WHEA-Logger", 17, &padding).repeat(6000);
        let start = std::time::Instant::now();
        assert_eq!(parse(&xml).unwrap().len(), 6000);
        let seconds = start.elapsed().as_secs_f64();
        assert!(seconds < 2.0, "{seconds} s");
    }

    #[test]
    fn display_reset_by_driver_name() {
        for (driver, want) in [
            ("amdwddmg", EventKind::Fault),
            ("amdkmdag", EventKind::Fault),
            ("amduw23g", EventKind::Fault),
            ("atikmdag", EventKind::Fault),
            ("somethingnew", EventKind::Fault),
            ("", EventKind::Fault),
            ("igfxn", EventKind::Other),
            ("igfxnd", EventKind::Other),
            ("igdkmdnd64", EventKind::Other),
            ("nvlddmkm", EventKind::Other),
        ] {
            let xml = event("Display", 4101, &format!("<Data>{driver}</Data><Data/>"));
            assert_eq!(one(&xml), want, "driver {driver:?}");
        }
        assert_eq!(one(&event("Display", 4101, "")), EventKind::Fault);
        assert_eq!(one(&event("Display", 4101, "<Data/>")), EventKind::Fault);
    }

    #[test]
    fn other_event_kinds() {
        for (provider, id, want) in [
            ("Display", 4109, EventKind::Fault),
            ("Display", 1, EventKind::Other),
            ("Microsoft-Windows-WHEA-Logger", 16, EventKind::Fault),
            ("Microsoft-Windows-WHEA-Logger", 17, EventKind::LinkError),
            ("Microsoft-Windows-WHEA-Logger", 18, EventKind::Fault),
            (
                "Microsoft-Windows-WER-SystemErrorReporting",
                1001,
                EventKind::Fault,
            ),
            ("Microsoft-Windows-Kernel-Power", 41, EventKind::Fault),
            ("Microsoft-Windows-Kernel-Power", 42, EventKind::Other),
            ("Microsoft-Windows-Eventlog", 104, EventKind::LogCleared),
            ("Service Control Manager", 4101, EventKind::Other),
        ] {
            assert_eq!(one(&event(provider, id, "")), want, "{provider} {id}");
        }
    }

    #[test]
    fn records_and_quotes() {
        let xml = format!(
            "{}\r\n{}",
            event("Display", 4101, "<Data Name='x'>amdwddmg</Data>"),
            event("Kernel-General", 16, "").replace('\'', "\"")
        );
        let events = parse(&xml).unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!((events[0].record, events[0].kind), (7, EventKind::Fault));
        assert_eq!(events[1].kind, EventKind::Other);
        assert_eq!(parse("").unwrap(), []);
    }

    #[test]
    fn only_a_cleared_system_log_counts() {
        for (channel, want) in [
            ("<Channel>System</Channel>", EventKind::LogCleared),
            ("<Channel>Application</Channel>", EventKind::Other),
            ("", EventKind::LogCleared),
        ] {
            let xml = event("Microsoft-Windows-Eventlog", 104, "").replace(
                "<EventData></EventData>",
                &format!(
                    "<UserData><LogFileCleared xmlns='x'><SubjectUserName>user</SubjectUserName>{channel}</LogFileCleared></UserData>"
                ),
            );
            assert_eq!(one(&xml), want, "{channel:?}");
        }
    }

    #[test]
    fn text_outside_records_is_an_error() {
        let good = event("Display", 1, "");
        for fine in [
            String::new(),
            " \r\n".to_string(),
            format!("\u{feff}<?xml version=\"1.0\" encoding=\"utf-8\"?>\r\n{good}\r\n"),
            format!("{good}{good}\n"),
            good.replace(
                " xmlns='http://schemas.microsoft.com/win/2004/08/events/event'",
                "",
            ),
        ] {
            assert!(parse(&fine).is_ok(), "{fine:?}");
        }
        for bad in [
            "The query could not be answered.".to_string(),
            "<?xml version='1.0'?> no access".to_string(),
            "<?xml version='1.0'".to_string(),
            format!("Warning: {good}"),
            format!("{good} more {good}"),
            format!("{good}<Eve"),
            format!("{good}<Event"),
            format!("<EventList>{good}"),
        ] {
            assert!(parse(&bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn damaged_records_are_errors() {
        let good = event("Display", 4101, "");
        for bad in [
            good.replace("</Event>", ""),
            good.replace("<EventRecordID>7</EventRecordID>", ""),
            good.replace("4101", "x"),
            good.replace("Provider", "Other"),
        ] {
            assert!(parse(&bad).is_err(), "{bad}");
        }
    }
}
