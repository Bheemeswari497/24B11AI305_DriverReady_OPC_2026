"""Gmail SMTP sender for approved Eventora customer quotations and owner notifications."""
import logging
import os
import re
import smtplib
from email.message import EmailMessage

log = logging.getLogger("eventora")

EMAIL_PATTERN = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def is_valid_email(email: str) -> bool:
    """Validate email address format."""
    return bool(EMAIL_PATTERN.match((email or "").strip()))


def send_quotation(to_email: str, subject: str, body: str) -> None:
    """Send an email over Gmail SMTP_SSL using credentials from environment variables."""
    gmail_address = (os.getenv("GMAIL_ADDRESS") or "").strip()
    gmail_password = (os.getenv("GMAIL_APP_PASSWORD") or "").strip()
    if not gmail_address or not gmail_password:
        raise RuntimeError("GMAIL_ADDRESS or GMAIL_APP_PASSWORD is missing.")
    if not is_valid_email(gmail_address):
        raise ValueError("Configured GMAIL_ADDRESS is not a valid email address.")
    if not is_valid_email(to_email):
        raise ValueError("Invalid recipient email address.")

    message = EmailMessage()
    message["From"] = gmail_address
    message["To"] = to_email.strip()
    message["Subject"] = subject
    message.set_content(body)
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15) as server:
            server.login(gmail_address, gmail_password)
            server.send_message(message)
        log.info("Email notification sent via Gmail SMTP_SSL")
    except smtplib.SMTPAuthenticationError:
        log.error("Gmail SMTP authentication failed (check GMAIL_ADDRESS and GMAIL_APP_PASSWORD).")
        raise
    except Exception as exc:
        log.error("Gmail SMTP delivery failed (%s).", type(exc).__name__)
        raise


def _send_safe(to_email: str, subject: str, body: str) -> tuple[bool, str, str]:
    """Send email safely without raising SMTP errors or logging credentials."""
    try:
        send_quotation(to_email=to_email, subject=subject, body=body)
        return True, "sent", f"Email sent to {to_email}"
    except smtplib.SMTPAuthenticationError:
        return (
            False,
            "smtp_auth_error",
            "Gmail authentication failed. Check GMAIL_ADDRESS and GMAIL_APP_PASSWORD.",
        )
    except (smtplib.SMTPException, OSError):
        return (
            False,
            "smtp_error",
            "Could not connect to Gmail SMTP server.",
        )


def _budget_display(event: dict) -> str:
    raw = event.get("budget_inr", event.get("budget", ""))
    try:
        return f"Rs. {float(raw):,.2f}"
    except (TypeError, ValueError):
        return f"Rs. {raw}"


def _build_customer_body(event: dict) -> str:
    event_id = event.get("event_id", "EVT")
    services_text = event.get("services") or "None specified"
    if isinstance(services_text, list):
        services_text = ", ".join(services_text) if services_text else "None specified"
    plan_text = (event.get("event_plan") or "").strip()
    plan_section = f"\nInitial Event Plan:\n{plan_text}\n" if plan_text else ""
    return (
        f"Hello {event.get('customer_name', 'Customer')},\n\n"
        f"Your event request ({event_id}) has been approved by the Eventora manager and recorded for coordinator follow-up.\n\n"
        f"Event Type : {event.get('event_type', '')}\n"
        f"Event Date : {event.get('event_date', '')}\n"
        f"Location   : {event.get('location', '')}\n"
        f"Guests     : {event.get('guest_count', '')}\n"
        f"Budget     : {_budget_display(event)}\n"
        f"Services   : {services_text}\n"
        f"Estimate   : {event.get('estimated_quote', '')}\n"
        f"{plan_section}\n"
        "Important: This quotation/confirmation records your approved event request only and is NOT a confirmed "
        "vendor booking, venue reservation, or payment.\n\n"
        "Regards,\nEventora AI Team\n"
    )


def _build_owner_body(event: dict, storage_backend: str, customer_email_note: str) -> str:
    event_id = event.get("event_id", "EVT")
    services_text = event.get("services") or "None specified"
    if isinstance(services_text, list):
        services_text = ", ".join(services_text) if services_text else "None specified"
    return (
        "Hello Eventora Manager,\n\n"
        f"An event request ({event_id}) was approved and recorded.\n\n"
        f"Customer       : {event.get('customer_name', '')}\n"
        f"Customer Email : {event.get('customer_email') or 'Not provided'}\n"
        f"Event Type     : {event.get('event_type', '')}\n"
        f"Event Date     : {event.get('event_date', '')}\n"
        f"Location       : {event.get('location', '')}\n"
        f"Guests         : {event.get('guest_count', '')}\n"
        f"Budget         : {_budget_display(event)}\n"
        f"Services       : {services_text}\n"
        f"Estimate       : {event.get('estimated_quote', '')}\n"
        f"Storage        : {storage_backend or 'saved'}\n"
        f"Customer Email : {customer_email_note}\n\n"
        "Note: Manager approval records the event request for follow-up only and does not confirm any vendor booking.\n\n"
        "Eventora AI System\n"
    )


def send_event_confirmation(event: dict, storage_backend: str = "") -> dict:
    """Send customer quotation (when valid email exists) and OWNER_EMAIL approval notification."""
    if str(event.get("approval_status", "")).strip().upper() != "APPROVED":
        return {
            "sent": False,
            "status": "skipped_not_approved",
            "detail": "Approval confirmation is not sent for unapproved or declined requests.",
            "owner_sent": False,
            "owner_status": "skipped_not_approved",
            "owner_detail": "Owner approval notification is not sent for declined requests.",
        }

    gmail_address = (os.getenv("GMAIL_ADDRESS") or "").strip()
    gmail_password = (os.getenv("GMAIL_APP_PASSWORD") or "").strip()
    creds_ok = bool(gmail_address and gmail_password and is_valid_email(gmail_address))

    event_id = event.get("event_id", "EVT")
    to_email = (event.get("customer_email") or "").strip()
    owner_email = (os.getenv("OWNER_EMAIL") or "").strip()

    # 1. Customer quotation email
    if not to_email:
        customer_sent, customer_status, customer_detail = (
            False,
            "skipped_missing_email",
            "No customer email address was provided.",
        )
    elif not is_valid_email(to_email):
        customer_sent, customer_status, customer_detail = (
            False,
            "skipped_invalid_email",
            "Customer email address format is invalid.",
        )
    elif not creds_ok:
        customer_sent, customer_status, customer_detail = (
            False,
            "skipped_missing_credentials",
            "Gmail credentials are not configured.",
        )
    else:
        customer_sent, customer_status, customer_detail = _send_safe(
            to_email=to_email,
            subject=f"Eventora Quotation & Request Approved ({event_id})",
            body=_build_customer_body(event),
        )

    # 2. Owner approval notification (sent even when customer_email is missing)
    if not owner_email:
        owner_sent, owner_status, owner_detail = (
            False,
            "skipped_missing_owner_email",
            "OWNER_EMAIL is not configured.",
        )
    elif not is_valid_email(owner_email):
        owner_sent, owner_status, owner_detail = (
            False,
            "skipped_invalid_owner_email",
            "OWNER_EMAIL format is invalid.",
        )
    elif not creds_ok:
        owner_sent, owner_status, owner_detail = (
            False,
            "skipped_missing_credentials",
            "Gmail credentials are not configured.",
        )
    else:
        owner_sent, owner_status, owner_detail = _send_safe(
            to_email=owner_email,
            subject=f"Eventora Approval Notification ({event_id}) - {event.get('customer_name', 'Customer')}",
            body=_build_owner_body(event, storage_backend, customer_detail),
        )

    return {
        "sent": customer_sent,
        "status": customer_status,
        "detail": customer_detail,
        "owner_sent": owner_sent,
        "owner_status": owner_status,
        "owner_detail": owner_detail,
    }
