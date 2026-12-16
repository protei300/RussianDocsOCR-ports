package net.russiandocs.android.scanner

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

object ScannerColors {
    val VerifiedGreen = Color(0xFF1B7A43)
    val VerifiedGreenContainer = Color(0xFFE6F4EC)
    val VerifiedGreenDark = Color(0xFF6EDB9B)
    val VerifiedGreenContainerDark = Color(0xFF123622)

    val WarningAmber = Color(0xFFA65E00)
    val WarningAmberContainer = Color(0xFFFFF2DE)
    val WarningAmberDark = Color(0xFFFFC266)
    val WarningAmberContainerDark = Color(0xFF3E2908)
}

private val LightColors = lightColorScheme(
    primary = Color(0xFF184E77),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFD6E9F8),
    onPrimaryContainer = Color(0xFF0A2A43),
    secondary = Color(0xFF2B6B8A),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFE1EFF6),
    onSecondaryContainer = Color(0xFF123344),
    tertiary = Color(0xFF1B7A43),
    onTertiary = Color(0xFFFFFFFF),
    background = Color(0xFFF4F7FA),
    onBackground = Color(0xFF141B22),
    surface = Color(0xFFFFFFFF),
    onSurface = Color(0xFF141B22),
    surfaceVariant = Color(0xFFE8EEF4),
    onSurfaceVariant = Color(0xFF4B5968),
    outline = Color(0xFFC5D0DC),
    outlineVariant = Color(0xFFDDE5EE),
    error = Color(0xFFB91C1C),
    errorContainer = Color(0xFFFEE2E2),
)

private val DarkColors = darkColorScheme(
    primary = Color(0xFF7CC4FA),
    onPrimary = Color(0xFF05243B),
    primaryContainer = Color(0xFF123B5C),
    onPrimaryContainer = Color(0xFFD6E9F8),
    secondary = Color(0xFF9ACCE4),
    onSecondary = Color(0xFF0B2A3A),
    secondaryContainer = Color(0xFF1A3A4C),
    onSecondaryContainer = Color(0xFFE1EFF6),
    tertiary = Color(0xFF6EDB9B),
    onTertiary = Color(0xFF072D17),
    background = Color(0xFF0E1318),
    onBackground = Color(0xFFE8EEF4),
    surface = Color(0xFF161D25),
    onSurface = Color(0xFFE8EEF4),
    surfaceVariant = Color(0xFF222C37),
    onSurfaceVariant = Color(0xFFA7B5C4),
    outline = Color(0xFF3A4857),
    outlineVariant = Color(0xFF28333F),
    error = Color(0xFFF87171),
    errorContainer = Color(0xFF4C1414),
)

@Composable
fun RussianDocsScannerTheme(
    darkTheme: Boolean = isSystemInDarkTheme(),
    content: @Composable () -> Unit,
) {
    MaterialTheme(
        colorScheme = if (darkTheme) DarkColors else LightColors,
        content = content,
    )
}
