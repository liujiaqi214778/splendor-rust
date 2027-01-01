//! Optional TLS (`tokio-rustls`) server configuration loader using `ring`.

use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;
use std::sync::Arc;

use rustls::ServerConfig;
use rustls::pki_types::CertificateDer;
use tokio_rustls::TlsAcceptor;

/// Load a PEM certificate chain and private key from disk into a `TlsAcceptor`.
pub fn load_tls_acceptor(
    cert_path: &Path,
    key_path: &Path,
) -> Result<TlsAcceptor, Box<dyn std::error::Error + Send + Sync>> {
    let cert_file = File::open(cert_path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("Failed to open TLS certificate '{}': {e}", cert_path.display()),
        )
    })?;
    let key_file = File::open(key_path).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("Failed to open TLS private key '{}': {e}", key_path.display()),
        )
    })?;
    acceptor_from_readers(&mut BufReader::new(cert_file), &mut BufReader::new(key_file))
}

/// Build a `TlsAcceptor` from in-memory PEM slices (useful for tests and embedded fixtures).
pub fn acceptor_from_pem(
    cert_pem: &[u8],
    key_pem: &[u8],
) -> Result<TlsAcceptor, Box<dyn std::error::Error + Send + Sync>> {
    acceptor_from_readers(&mut BufReader::new(cert_pem), &mut BufReader::new(key_pem))
}

fn acceptor_from_readers(
    cert_reader: &mut dyn io::BufRead,
    key_reader: &mut dyn io::BufRead,
) -> Result<TlsAcceptor, Box<dyn std::error::Error + Send + Sync>> {
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(cert_reader)
        .collect::<Result<Vec<_>, _>>()?;
    if certs.is_empty() {
        return Err("TLS certificate PEM contains no X.509 certificates".into());
    }
    let key = rustls_pemfile::private_key(key_reader)?
        .ok_or("TLS private key PEM contains no supported private key (PKCS#8/PKCS#1/SEC1)")?;

    // Use `ring` (already shared with `reqwest`) to avoid pulling `aws-lc-sys` C/CMake builds.
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_no_client_auth()
        .with_single_cert(certs, key)?;
    Ok(TlsAcceptor::from(Arc::new(config)))
}
